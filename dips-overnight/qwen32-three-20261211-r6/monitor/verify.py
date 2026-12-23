#!/usr/bin/env python3
"""Read-only two-round verifier; saves byte-exact evidence, never launches jobs."""
import argparse,datetime,hashlib,json,math,time
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--root',default='/data/di-ps/overnight-20261202/qwen32-three-platform-20261210')
p.add_argument('--job',default='q32-three-20261210-r5')
p.add_argument('--inputs',help='Directory containing read-only captured ps-events.jsonl and master.json')
p.add_argument('--max-age-seconds',type=float,default=180)
a=p.parse_args();root=Path(a.root)
inputs=Path(a.inputs) if a.inputs else root/'diagnostics/r5-live-inputs'
started=time.time();stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+str(time.time_ns())
out=Path('/data/di-ps/overnight-20261202/qwen32-three-platform-20261210/artifacts/verification/q32-three-20261211-r6/monitor/verification')/stamp;out.mkdir(parents=True,exist_ok=False)
sources={'ps-events.jsonl':inputs/'ps-events.jsonl','master.json':inputs/'master.json',
 'resources.jsonl':root/'artifacts/verification'/a.job/'resources.jsonl'}
manifest={};blobs={};issues=[]
for name,source in sources.items():
 try:
  stat=source.stat();blob=source.read_bytes();(out/name).write_bytes(blob);blobs[name]=blob
  manifest[name]={'source':str(source),'bytes':len(blob),'sha256':hashlib.sha256(blob).hexdigest(),'sourceMtimeUnix':stat.st_mtime,'readCompletedUnix':time.time()}
 except (OSError,ValueError) as exc:issues.append({'input':name,'error':str(exc)})
def lines(name):
 rows=[]
 for index,line in enumerate(blobs.get(name,b'').splitlines(),1):
  if not line.strip():continue
  try:rows.append(json.loads(line))
  except (ValueError,UnicodeError) as exc:issues.append({'input':name,'line':index,'error':str(exc)})
 return rows
events=lines('ps-events.jsonl');samples=lines('resources.jsonl')
try:master=json.loads(blobs.get('master.json',b'{}'))
except (ValueError,UnicodeError) as exc:master={};issues.append({'input':'master.json','error':str(exc)})
last=samples[-1] if samples else {};now=time.time()
expected={'worker1':2048,'worker2':2048,'worker3':2048};rounds={};all_rounds=True
for v in (1,2):
 publications=[x for x in events if x.get('event')=='published' and x.get('version')==v]
 publication_ok=len(publications)==1 and publications[0].get('contributions')==expected
 downloads={};all_downloads=True
 for worker in expected:
  ds=[x for x in events if x.get('event')=='transfer_done' and x.get('action')=='download' and x.get('baseVersion')==v and x.get('workerId')==worker]
  ranks=sorted(set(x.get('rank') for x in ds if isinstance(x.get('rank'),int)))
  ok=ranks==list(range(8));all_downloads &= ok
  downloads[worker]={'passed':ok,'ranks':ranks,'eventCount':len(ds),'lastUnixNs':max((x.get('unixNs',0) for x in ds),default=None)}
 rounds[str(v)]={'passed':publication_ok and all_downloads,'publicationPassed':publication_ok,'publications':publications,'downloads':downloads}
 all_rounds &= rounds[str(v)]['passed']
master_ok=master.get('status')=='RUNNING' and isinstance(master.get('version'),int) and master['version']>=2
master_time=master.get('snapshotUnixTime');sample_time=last.get('unixTime')
def fresh(t):return isinstance(t,(int,float)) and -30<=now-t<=a.max_age_seconds
workers={}
for node,worker in (('metax','worker1'),('huawei','worker2'),('kunlun','worker3')):
 d=last.get('progress',{}).get(node,{})
 step=d.get('localStep');version=d.get('version');latest=d.get('latest') or {};base=latest.get('baseVersion');loss=latest.get('loss');index=latest.get('step')
 ok=isinstance(step,int) and step>=33 and isinstance(version,int) and version>=2 and isinstance(base,int) and base>=2 and isinstance(index,int) and index>=32 and isinstance(loss,(int,float)) and not isinstance(loss,bool) and math.isfinite(loss)
 workers[worker]={'node':node,'passed':ok,'localStep':step,'version':version,'phase':d.get('phase'),'latest':{k:latest.get(k) for k in ('step','baseVersion','loss','seconds','completedUnixTime')},'notReady':d.get('notReady')}
# A contemporaneous Master and resource sample are required; old successes cannot mask a stopped run.
freshness={'passed':fresh(master_time) and fresh(sample_time),'maxAgeSeconds':a.max_age_seconds,'masterSnapshotUnix':master_time,'resourceSampleUnix':sample_time,'masterAgeSeconds':now-master_time if isinstance(master_time,(int,float)) else None,'resourceAgeSeconds':now-sample_time if isinstance(sample_time,(int,float)) else None}
passed=not issues and all_rounds and master_ok and freshness['passed'] and all(w['passed'] for w in workers.values())
result={'status':'PASS' if passed else 'PENDING','job':a.job,'readStartedUnix':started,'checkedUnix':now,'inputManifest':manifest,'inputIssues':issues,'rounds':rounds,'master':{'passed':master_ok,'version':master.get('version'),'status':master.get('status'),'reason':master.get('reason'),'failureEvents':master.get('failureEvents')},'workers':workers,'freshness':freshness,'semantics':'Two complete v1/v2 publication-download rounds plus all three Workers training with baseVersion>=2. Not a three-hour stability or full-model numerical-equivalence claim.'}
(out/'verification.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir() if f.is_file()}
(out/'SHA256.json').write_text(json.dumps(hashes,indent=2))
latest={'status':result['status'],'evidenceDirectory':str(out),'checkedUnix':now,'verificationSha256':hashes['verification.json']}
tmp=Path('/data/di-ps/overnight-20261202/qwen32-three-platform-20261210/artifacts/verification/q32-three-20261211-r6/monitor/verification/LATEST.tmp');tmp.write_text(json.dumps(latest,indent=2));tmp.replace(Path('/data/di-ps/overnight-20261202/qwen32-three-platform-20261210/artifacts/verification/q32-three-20261211-r6/monitor/verification/LATEST.json'))
print(json.dumps({**latest,'master':result['master'],'workers':workers,'roundPassed':{v:d['passed'] for v,d in rounds.items()},'freshness':freshness,'inputIssues':issues},ensure_ascii=False,indent=2))
