"""Run on MuXi after/during smoke: collect capacity and numerical evidence, no training."""
from pathlib import Path
import json, statistics, time
root=Path('/data/di-ps/overnight-20261202/qwen3-32b-performance-20261208')
out={'checkedUnix':time.time(),'tag':'smoke-host','fullModelOptimizerOracle':False}
old=root/'jobs/smoke';new=root/'jobs/smoke-host'
def read(p):return json.loads(p.read_text()) if p.exists() else None
out['smallRegression']=read(root/'HOST-MOMENTS-REGRESSION-PASS.json')
out['smokeGate']=read(root/'SMOKE-HOST-PASS.json')
a=read(old/'MODEL-SNAPSHOT-LATEST.json')
b=read(new/'model-snapshots/v1/manifest.json')
out['oldV1Snapshot']=a
out['newV1Snapshot']=b
if a and b:
 out['v1SnapshotFileEntryEqual']=a['file']==b['file']
 out['v1SnapshotHashEqual']=a['file'].get('sha256')==b['file'].get('sha256') if 'sha256' in a['file'] and 'sha256' in b['file'] else None
progress=read(old/'runs/worker1/training/progress.json')
rank=read(new/'runs/worker1/training/rank-0.json')
if progress and rank:
 x=progress['latest'];y=rank['steps'][0]
 out['firstStepComparison']={k:{'original':x.get(k),'hostMoments':y.get(k),'exactEqual':x.get(k)==y.get(k)} for k in ('loss','gradNorm','supervisedTokens','baseVersion')}
 out['steps']=rank['steps']
rows=[]
for p in sorted((new/'optimizer-host-metrics').glob('rank-*.jsonl')):
 for line in p.read_text().splitlines():
  d=json.loads(line);d.pop('hostMomentParameters',None);rows.append(d)
out['optimizerRows']=rows
if rows:
 out['maxPeakAllocatedGiB']=max(x['peakAllocatedBytes'] for x in rows)/2**30
 out['maxPeakReservedGiB']=max(x['peakReservedBytes'] for x in rows)/2**30
 out['hostMomentGiBPerRank']=sorted(set(x['hostMomentBytes']/2**30 for x in rows))
 out['perStepCriticalRankMax']=[dict(step=s,**{k:max(x[k] for x in rows if x['step']==s) for k in ('hostToDeviceSeconds','offloadedAdamGpuSeconds','deviceToHostSeconds','optimizerWallSeconds')}) for s in sorted(set(x['step'] for x in rows))]
path=root/'HOST-MOMENTS-SCORE.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2));tmp.replace(path)
print(json.dumps({k:v for k,v in out.items() if k not in ('optimizerRows','steps','smallRegression','oldV1Snapshot','newV1Snapshot')},indent=2))
