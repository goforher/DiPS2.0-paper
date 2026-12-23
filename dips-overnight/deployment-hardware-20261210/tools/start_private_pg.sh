#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "${1:?absolute experiment control directory}"
pg_root=$PWD
port=${2:-55483}
expected=de8485f4ce9c32e3ddfeef0b7c261eed1cecb54c9bcd170e437ff454cb292b42
if [[ $(id -u) == 0 || -e dbdata || -e database.dsn ]]; then
  echo 'Run once, as the experiment owner, in a fresh control directory.' >&2
  exit 1
fi
printf '%s  %s\n' "$expected" postgresql-16.10.tar.bz2 | sha256sum -c -
mkdir -m 700 build socket
tar -xjf postgresql-16.10.tar.bz2 -C build --strip-components=1
(
  cd build
  ./configure --prefix="$pg_root/pgbin" --without-icu --without-readline --without-zlib > ../configure.log 2>&1
  make -j8 > ../make.log 2>&1
  make install > ../install.log 2>&1
)
python3 -c 'import secrets; print(secrets.token_hex(32))' > init.password
"$pg_root/pgbin/bin/initdb" -D dbdata --username=dips_bench --auth-local=scram-sha-256 \
  --auth-host=scram-sha-256 --encoding=UTF8 --no-locale --pwfile=init.password > initdb.log
"$pg_root/pgbin/bin/pg_ctl" -w -D dbdata -l "$pg_root/postgres.log" \
  -o "-h 127.0.0.1 -p $port -k $pg_root/socket" start
python3 - "$port" <<'PY'
from pathlib import Path
import sys

password = Path("init.password")
dsn = f"host=127.0.0.1 port={int(sys.argv[1])} dbname=postgres user=dips_bench password={password.read_text().strip()}"
Path("database.dsn").write_text(dsn + "\n")
password.unlink()
PY
"$pg_root/pgbin/bin/pg_isready" -h 127.0.0.1 -p "$port"
