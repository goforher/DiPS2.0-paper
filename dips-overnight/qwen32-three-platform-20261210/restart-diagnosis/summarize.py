#!/usr/bin/env python3
"""Offline PID cross-check and hashes for the collected evidence."""
import datetime
import hashlib
import json
from pathlib import Path
import re

root = Path(__file__).resolve().parent
matches = []
for lineno, line in enumerate((root / 'r4-resources.jsonl').read_text().splitlines(), 1):
    row = json.loads(line)
    for device in row['devices']:
        if device['node'] == 'kunlun' and '550373' in device.get('raw', ''):
            matches.append(dict(
                sourceLine=lineno,
                unixTime=row['unixTime'],
                beijing=datetime.datetime.fromtimestamp(row['unixTime'], datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
                progress=row.get('progress', {}).get('kunlun'),
                lines=[x for x in device['raw'].splitlines() if re.search(r'55037[0-9]', x)],
            ))
assert matches, 'No matching historical PID sample'
(root / 'r4-pid-match.json').write_text(json.dumps(dict(source='r4-resources.jsonl', sampleCount=len(matches), first=matches[0], last=matches[-1]), indent=2) + '\n')
files = sorted(p for p in root.iterdir() if p.is_file() and p.name != 'SHA256SUMS')
(root / 'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest() + '  ' + p.name + '\n' for p in files))
print('Matched historical samples:', len(matches))
print('Last matching sample:', matches[-1]['beijing'], 'source line', matches[-1]['sourceLine'])
