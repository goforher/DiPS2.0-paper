#!/usr/bin/env python3
"""Read-only collection for the r4 Kunlun interruption; writes local evidence only."""
import datetime
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

out = Path(__file__).resolve().parent
remote_root = '/data/di-ps/overnight-20261202/qwen32-three-platform-20261210'
commands = {
    'kunlun-stop-audit.txt': ('kunlun', 'sudo -n journalctl _COMM=sudo --since "2026-12-10 14:40:30" --until "2026-12-10 14:42:10" --no-pager -o short-iso | grep "COMMAND=" | grep "q32-three-20261210-r4-kunlun"'),
    'kunlun-stop-session.txt': ('kunlun', 'sudo -n journalctl _PID=683296 --since "2026-12-10 14:40:00" --until "2026-12-10 14:43:00" --no-pager -o verbose | grep -E "^[[:space:]]+(_SYSTEMD_SESSION|_AUDIT_SESSION|_AUDIT_LOGINUID|_UID|_COMM|_EXE|_CMDLINE|MESSAGE|_PID|_SYSTEMD_CGROUP)="'),
    'kunlun-kernel-order.txt': ('kunlun', 'sudo -n journalctl -k --since "2026-12-10 14:30:00" --until "2026-12-10 14:42:10" --no-pager -o short-iso | grep -Ei "Xid|err task|reason\\[|out of memory|oom-kill|killed process|kill process"'),
    'kunlun-watchdog-and-state.txt': ('kunlun', 'date -u; ps -o pid,stat,wchan:32,etime,args -p 536570; cat /tmp/q32-three-20261210-r4-kunlun-deadline.log; sudo -n docker inspect --format "State={{json .State}} Cmd={{json .Config.Cmd}} Entrypoint={{json .Config.Entrypoint}} Memory={{.HostConfig.Memory}} Labels={{json .Config.Labels}}" q32-three-20261210-r4-kunlun'),
    'r4-watchdog-source.txt': ('metax', f'sed -n "113,147p" {remote_root}/source-r4/example/qwen32-three-platform-3h/run.py; cat {remote_root}/artifacts/verification/q32-three-20261210-r4/BUDGET.json'),
    'r4-resources.jsonl': ('metax', f'cat {remote_root}/artifacts/verification/q32-three-20261210-r4/resources.jsonl'),
}
manifest = {}
for filename, (node, command) in commands.items():
    remote_command = command if node == 'metax' else 'ssh -o BatchMode=yes -o ConnectTimeout=15 ailab@10.201.6.48 ' + shlex.quote(command)
    argv = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'ailab@10.201.6.9', remote_command]
    result = subprocess.run(argv, capture_output=True, timeout=90)
    (out / filename).write_bytes(result.stdout)
    if result.stderr:
        (out / (filename + '.stderr')).write_bytes(result.stderr)
    manifest[filename] = dict(node=node, command=command, argv=argv, returncode=result.returncode, size=len(result.stdout), sha256=hashlib.sha256(result.stdout).hexdigest())
(out / 'COLLECTION.json').write_text(json.dumps(dict(collectedUtc=datetime.datetime.now(datetime.timezone.utc).isoformat(), files=manifest), indent=2) + '\n')
for filename, data in manifest.items():
    print(filename, data['returncode'], data['size'], data['sha256'])
