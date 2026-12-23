#!/usr/bin/env python3
"""Read-only evidence collection. Does not start, stop, or edit remote jobs."""
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

out = Path(__file__).resolve().parent
commands = {
    'stop-audit.txt': 'sudo -n journalctl _COMM=sudo --since "2026-12-10 15:12:00" --until "2026-12-10 15:18:00" --no-pager -o short-iso | grep "COMMAND=" | grep "q32-three-20261210-r5-kunlun"',
    'stop-session.txt': 'sudo -n journalctl _PID=789170 --since "2026-12-10 15:12:00" --until "2026-12-10 15:18:00" --no-pager -o verbose | grep -E "^[[:space:]]+(_SYSTEMD_SESSION|_AUDIT_SESSION|_AUDIT_LOGINUID|_UID|_COMM|_EXE|_CMDLINE|MESSAGE|_PID|_SYSTEMD_CGROUP)="',
    'kernel-order.txt': 'sudo -n journalctl -k --since "2026-12-10 15:12:00" --until "2026-12-10 15:18:00" --no-pager -o short-iso | grep -Ei "Xid|err task|reason\\[|out of memory|oom-kill|killed process|kill process"',
    'r5-container-state.txt': 'date -u; sudo -n docker inspect --format "Id={{.Id}} State={{json .State}} Labels={{json .Config.Labels}}" q32-three-20261210-r5-kunlun',
    'xpu-smi.txt': 'date -u; xpu-smi',
    'vllm-owner.txt': 'date -u; for p in 795249 795250 795251 795252; do echo PID=$p; ps -o pid,ppid,lstart,comm -p "$p"; sudo -n cat /proc/$p/cgroup; done; sudo -n docker inspect --format "Id={{.Id}} Name={{.Name}} Image={{.Config.Image}} Pid={{.State.Pid}} Status={{.State.Status}} Labels={{json .Config.Labels}}" GuoWang-Qwen-Deploy-Matrix-20261210; sudo -n docker top GuoWang-Qwen-Deploy-Matrix-20261210 -eo pid,ppid,lstart,comm',
}
manifest = {}
for name, command in commands.items():
    argv = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'ailab@10.201.6.9', 'ssh -o BatchMode=yes -o ConnectTimeout=15 ailab@10.201.6.48 ' + shlex.quote(command)]
    result = subprocess.run(argv, capture_output=True, timeout=90)
    (out / name).write_bytes(result.stdout)
    if result.stderr:
        (out / (name + '.stderr')).write_bytes(result.stderr)
    manifest[name] = dict(command=command, argv=argv, returncode=result.returncode, size=len(result.stdout), sha256=hashlib.sha256(result.stdout).hexdigest())
(out / 'COLLECTION.json').write_text(json.dumps(dict(collectedUtc=datetime.datetime.now(datetime.timezone.utc).isoformat(), files=manifest), indent=2) + '\n')
for name, value in manifest.items():
    print(name, value['returncode'], value['size'], value['sha256'])
