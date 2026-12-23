"""Freeze two-arm timing from fast-only calibration, before the paired runs."""
import argparse
import json
import math
import statistics
import time
from pathlib import Path
from contributions import capture
from di_ps.distributed.common import atomic_json

base = Path('/data/di-ps/deployment-hardware-20261210-mx1')
job = base/'jobs/fast-native2'
record = base/'records/fast-native2'
policy = base/'control/measurement-policy.json'
if policy.exists():
    raise FileExistsError(policy)
deadline = time.monotonic() + 2400
while time.monotonic() < deadline:
    rows = []
    for line in (job/'runs/worker1/worker.log').read_text(errors='replace').splitlines():
        if line.startswith('SFT step '):
            rows.append(json.loads(line.partition('SFT step ')[2]))
    by_step = {row['step']: row for row in rows}
    # Native steps are zero-based. Differences between steps 2, 3 and 4 omit cold startup.
    if all(i in by_step for i in (1,2,3)):
        break
    time.sleep(1)
else:
    raise TimeoutError('fast-only training did not complete four steps')
times = [by_step[i]['completedUnixTime'] for i in (1,2,3)]
intervals = [b-a for a,b in zip(times,times[1:])]
period = statistics.median(intervals)
seconds = max(240, math.ceil(6 * period))
delay = math.ceil(2 * period)
atomic_json(policy,dict(formula='max(240,ceil(6*median(cycles))); delay=ceil(2*median(cycles))',
                         sample='native step completions 2,3,4 in fast-only job',job=job.name,
                         cyclesSeconds=intervals,periodSeconds=period,windowSeconds=seconds,
                         slowWorkerDelaySeconds=delay,steps=8))
while not (record/'window.json').exists() and time.monotonic()<deadline:
    time.sleep(0.5)
first=json.loads((record/'window.json').read_text())
if not first['startsBeforeAnyDecision']:
    raise RuntimeError('missing common initial cut')
if seconds==240:
    extended=first
else:
    end_at=first['start']['snapshotUnixTime']+seconds
    remaining=end_at-time.time()
    if remaining<=1:
        raise TimeoutError('missed preregistered extended boundary')
    suffix=capture(job,remaining)
    extended=dict(suffix,start=first['start'],requestedDurationSeconds=seconds,
                  trigger=first['trigger'],startsBeforeAnyDecision=True,
                  triggerSnapshotUnixTime=first['triggerSnapshotUnixTime'])
    if abs(extended['end']['snapshotUnixTime']-end_at)>0.5:
        raise RuntimeError('extended boundary exceeds 0.5s tolerance')
atomic_json(record/'formal-window.json',extended)
