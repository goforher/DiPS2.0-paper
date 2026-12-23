"""Isolated three-vendor Qwen3-32B, equal data partitions, bounded three-hour run."""
import argparse, concurrent.futures, hashlib, importlib.util, io, json, os, shlex, subprocess, sys, tarfile, threading, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
R=ROOT.parent
spec=importlib.util.spec_from_file_location('q32_base',ROOT/'example/kunlun-heterogeneous/run.py')
base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)
JOB='q32-three-20261210-r5'
OUT=R/'artifacts/verification'/JOB
base.KUNLUN_CONTAINER=JOB+'-kunlun'
base.COLLECT_FOUR=base.COLLECT_FOUR.replace("'runs/*/training/progress.json'","'runs/*/training/progress.json','ps-events.jsonl','optimizer-host-metrics/*/*.jsonl','MODEL-SNAPSHOT-LATEST.json','model-snapshots/*/manifest.json'")
TEMPLATES=dict(base.TEMPLATES,kunlun='dips-kunlun-megatron-20261118')
HUAWEI_TEMPLATE_PYTHONPATH='/workspace/src:/workspace/src:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe'

def write(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.new');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)
def sample():
 def one(n):
  try:return dict(node=n,raw=base.host(n,{'metax':['mx-smi'],'huawei':['npu-smi','info'],'kunlun':['xpu-smi']}[n],timeout=45).decode())
  except Exception as e:return dict(node=n,error=repr(e))
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as p:return dict(unixTime=time.time(),devices=list(p.map(one,('metax','huawei','kunlun'))))
def idle():
 d=sample()
 for x in d['devices']:
  raw=x.get('raw','').lower();n=x['node']
  ok={'metax':'no process found' in raw,'huawei':raw.count('no running processes found in npu ')==8,'kunlun':'no running processes found' in raw}[n]
  if not ok:raise RuntimeError('not idle: '+n)
 return d

def snapshot():
 out=io.BytesIO();hashes={}
 with tarfile.open(fileobj=out,mode='w:gz') as t:
  for p in sorted(ROOT.rglob('*')):
   if p.is_file() and '__pycache__' not in p.parts:
    name=str(p.relative_to(ROOT));t.add(p,arcname=name);hashes[name]=hashlib.sha256(p.read_bytes()).hexdigest()
 (OUT/'source.tar.gz').write_bytes(out.getvalue());write(OUT/'source-sha256.json',hashes)
 write(OUT/'source-provenance.json',dict(root=str(ROOT),archiveSha256=hashlib.sha256(out.getvalue()).hexdigest(),files=len(hashes),semantics='frozen prior 32B training source, host-moment storage patch, control-group warmup, metric device filter; current demo helpers'))
 return out.getvalue()

def setup(model_host_path):
 before=idle();OUT.mkdir(parents=True,exist_ok=False);write(OUT/'preflight.json',before)
 payload=snapshot()
 for node in ('metax','huawei','biren','kunlun'):
  template=json.loads(base.docker(node,['inspect',TEMPLATES[node]]))[0]
  name=JOB+'-'+node
  # Capture writable runtime packages without changing or pausing the original container.
  image=json.loads((R/'artifacts/verification/q32-three-20261210-r1'/(node+'-container.json')).read_text())['image']
  base.docker(node,['image','inspect',image],timeout=30)
  source='/tmp/'+JOB+'-'+node+'-source'
  assets=(str(R/'role-assets'/node) if node=='metax' else '/tmp/'+JOB+'-'+node+'-jobs')
  if node=='biren':assets=str(Path(model_host_path).parent/'q32-three-20261210-job-data')
  base.host(node,['mkdir','-p',source,assets]);base.host(node,['tar','-xzf','-','-C',source],payload)
  command=['run','-d','--name',name,'--label','dips.experiment='+JOB,'--network','host','--restart=no','--shm-size=64g','-w','/tmp']
  for e in template['Config']['Env']:
   if not e.startswith('PYTHONPATH='):command+=['-e',e]
  work='/workspace/source' if node=='kunlun' else '/workspace'
  vendor_pythonpath=next((e.split('=',1)[1] for e in template['Config']['Env'] if e.startswith('PYTHONPATH=')), '')
  pythonpath=work+'/src'+(':'+vendor_pythonpath if vendor_pythonpath else '')
  command+=['-e','PYTHONPATH='+pythonpath,'-e','PYTHONDONTWRITEBYTECODE=1']
  for m in template['Mounts']:
   if m['Destination'] not in ('/workspace','/workspace/source','/assets/jobs'):
    command+=['-v',m['Source']+':'+m['Destination']+('' if m['RW'] else ':ro')]
  command+=['-v',source+':'+work+':ro','-v',assets+':/assets/jobs']
  if node=='metax':command+=['-v',str(R/'data')+':/run-data:ro','-e','MACA_SMALL_PAGESIZE_ENABLE=1']
  if node=='biren':command+=['-v',model_host_path+':/run-model:ro']
  if node=='kunlun':
   for d in template['HostConfig'].get('Devices') or []:command+=['--device',d['PathOnHost']+':'+d['PathInContainer']+':'+d['CgroupPermissions']]
   for g in template['HostConfig'].get('GroupAdd') or []:command+=['--group-add',g]
  elif node!='biren':command+=['--privileged']
  command+=['--entrypoint','bash',image,'-c','sleep infinity']
  cid=base.docker(node,command,timeout=180).decode().strip()
  write(OUT/(node+'-container.json'),dict(container=name,id=cid,image=image,template=template['Id'],source=source,jobAssetDirectory=assets,pythonPath=pythonpath,templatePythonPath=vendor_pythonpath))
  print('PREPARED '+node,flush=True)
 write(OUT/'plan.json',Coordinator(options()).training_spec())
 base.audit_source(JOB,OUT,phase='prepared')

def options():
 a=base.arguments(JOB,OUT/'training',False,1000000)
 settings=dict(tp=8,pp=1,dp=1,optimizer_mode='replicated',sequence_parallel=False,overlap_grad_reduce=False,overlap_param_gather=False,wire_dtype='BFLOAT16',model_directory='/run-model',model_label='Qwen3-32B',steps_per_sync=16,
 metax_micro_batch=1,huawei_micro_batch=1,metax_accumulation=1,huawei_accumulation=1,dataset_npz='/run-data/train/train.npz',dataset_metadata='/run-data/train/metadata.json',
 validation_npz='/run-data/validation/validation.npz',validation_metadata='/run-data/validation/metadata.json',validation_interval=16,full_validation_interval=256,validation_examples=16,
 tensorboard=True,ascend_deterministic=True,ascend_hccl_buffer_mib=64,ascend_expandable_segments=True,metax_mccl_buffer_bytes=1048576,metax_mccl_max_channels=8,metax_disable_p2p=False,
 ps_memory_gib=1400,source_load_workers=4,norm_workers=12,timeout=10800,io_timeout=3600,join_timeout=1800,lease_seconds=3600,ps_optimized=False,ps_native_library=None,
 ps_optimizer='nesterov',ps_lr=0.8,ps_momentum=0.9,ps_clip_pseudo_grad=1.0,seed=42,master_port=59610,ps_port=59620,advertise_host='10.201.6.20',sequence_length=128)
 for k,v in settings.items():setattr(a,k,v)
 return a

class Coordinator(base.FourHostCoordinator):
 def training_spec(self):
  s=super().training_spec();s['workers'][2]=dict(s['workers'][0],node='kunlun',backend='megatron',devices=list(range(8)))
  for w in s['workers']:w.update(optimizerOptions=dict(clipGradNorm=1.0),attentionBackend='platform-flash')
  s['psOptimizer']['normThreads']=12
  return s
 def runtime_environment(self):
  e=super().runtime_environment()
  for name in ('worker1','worker2','worker3'):
   e.setdefault(name,{}).update(DI_PS_MATCHED_DEVICE_ADAM='1',DI_PS_GPU_ADAM_HOST_MOMENT_BYTES=str(8*2**30),DI_PS_GPU_ADAM_HOST_LOG=self.job+'/optimizer-host-metrics/'+name,
    DI_PS_DATA_AUDIT='1',DI_PS_STAGE_TIMING='1',DI_PS_DIAGNOSTIC_STAGE_TIMING='1',DI_PS_PROCESS_GROUP_TIMEOUT_SECONDS='3600',HCCL_EXEC_TIMEOUT='3600',HCCL_CONNECT_TIMEOUT='3600',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',GLOO_SOCKET_IFNAME='lo',DI_PS_ISOLATE_OPTIONAL_PACKAGES='1',
    DI_PS_MEGATRON_SOURCE='/assets/megatron-runtime/upstream-d580efc',TORCH_ALLOW_TF32_CUBLAS_OVERRIDE='0')
  e['worker1']['MCCL_P2P_DISABLE']='0'
  e['worker1']['MACA_SMALL_PAGESIZE_ENABLE']='1'
  receipt=OUT/'huawei-container.json'
  e['worker2']['PYTHONPATH']=json.loads(receipt.read_text())['pythonPath'] if receipt.exists() else '/workspace/src:'+HUAWEI_TEMPLATE_PYTHONPATH
  e['ps0']=dict(LAYOUT_EVENTS=self.job+'/ps-events.jsonl',LAYOUT_RUN_ID=JOB,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
  return e
 def role_command(self,name):
  c=super().role_command(name)
  if name=='ps0':
   i=c.index('-m');assert c[i+1]=='di_ps.distributed'
   c[i:i]=['/workspace/example/qwen32-three-platform-3h/ps_observed.py']
  return c
 def transfer_small(self,*a,**kw):kw['limit_bytes']=128<<20;return super().transfer_small(*a,**kw)
 def launch(self,name):
  if name.startswith('worker') and not getattr(self,'_deadline_started',False):
   budget=json.loads((R/'artifacts/verification/q32-three-20261210-r1/BUDGET.json').read_text())
   deadline=budget['deadlineUnix']
   if time.time() >= deadline-120:raise RuntimeError('Original three-hour budget exhausted; no restart')
   budget['inheritedFrom']='q32-three-20261210-r1'
   write(OUT/'BUDGET.json',budget)
   self._deadline_started=True
   for node in self.nodes:
    receipt=json.loads((OUT/(node+'-container.json')).read_text())
    code='import time,subprocess; time.sleep(max(0,'+str(deadline-60)+'-time.time())); subprocess.run('+repr((['sudo','-n','docker'] if node in ('metax','kunlun') else ['docker'])+['stop','--time','30',receipt['id']])+',timeout=50)'
    cmd='nohup python3 -c '+shlex.quote(code)+' > /tmp/'+JOB+'-'+node+'-deadline.log 2>&1 < /dev/null &'
    base.host(node,['bash','-c',cmd])
  return super().launch(name)
 def run(self):
  rc=super().run()
  path=self.output/'summary.json'
  if path.exists():
   result=json.loads(path.read_text())
   if str(result.get('failure','')).startswith("TimeoutError('Three-hour budget reached"):
    result.update(status='BUDGET_STOPPED',orchestratorStatus='FAIL',trainingCompletedAllRequestedSteps=False,
                  firstSyncGatePassed=(OUT/'FIRST-SYNC-GATE-PASS.json').exists(),stableSyncGatePassed=(OUT/'STABLE-SYNC-GATE-PASS.json').exists(),budget=json.loads((OUT/'BUDGET.json').read_text()))
    write(path,result)
    write(OUT/'BUDGET-STOPPED.json',result)
    return 0
  return rc
 def wait_roles(self):
  deadline=json.loads((OUT/'BUDGET.json').read_text())['deadlineUnix']
  while time.time()<deadline-120:
   codes={k:p.poll() for k,p in self.processes.items()}
   bad={k:v for k,v in codes.items() if v not in (None,0)}
   if bad:raise RuntimeError('Roles failed: '+json.dumps(bad))
   if all(v is not None for v in codes.values()):return codes
   time.sleep(2)
  raise TimeoutError('Three-hour budget reached; coordinated cancellation and collection')

def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['plan','setup','train']);p.add_argument('--model-host-path');a=p.parse_args()
 if a.action=='plan':print(json.dumps(Coordinator(options()).training_spec(),indent=2));return
 if a.action=='setup':assert a.model_host_path;setup(a.model_host_path);return
 before=idle();write(OUT/'pretrain-idle.json',before)
 c=Coordinator(options());stop=threading.Event()
 def watch():
  with (OUT/'resources.jsonl').open('a',buffering=1) as f:
   while not stop.is_set():
    sample_row=sample();progress={}
    for i,n in enumerate(('metax','huawei','kunlun'),1):
     path=c.job+'/runs/worker'+str(i)+'/training/progress.json'
     try:progress[n]=json.loads(base.docker(n,['exec','-w','/tmp',JOB+'-'+n,'cat',path],timeout=30))
     except Exception as ex:progress[n]={'notReady':repr(ex)}
    sample_row['progress']=progress
    budget=OUT/'BUDGET.json'
    if budget.exists() and time.time()>=json.loads(budget.read_text())['deadlineUnix']-600 and not (OUT/'FINAL-SNAPSHOT-REQUESTED.json').exists():
     try:
      base.docker('biren',['exec','-w','/tmp',JOB+'-biren','touch',c.job+'/SAVE-MODEL-REQUEST'],timeout=30)
      write(OUT/'FINAL-SNAPSHOT-REQUESTED.json',dict(unixTime=time.time()))
     except Exception:pass
    f.write(json.dumps(sample_row)+'\n')
    if all(v.get('localStep',0)>=17 and v.get('version',0)>=1 for v in progress.values()) and not (OUT/'FIRST-SYNC-GATE-PASS.json').exists():
     write(OUT/'FIRST-SYNC-GATE-PASS.json',dict(checkedUnix=time.time(),progress=progress,note='all workers completed H16 PS cycle and trained using v1'))
    if len(progress)==3 and all(v.get('localStep',0)>=33 and v.get('version',0)>=2 and (v.get('latest') or {}).get('baseVersion',-1)>=2 for v in progress.values()) and not (OUT/'STABLE-SYNC-GATE-PASS.json').exists():
     write(OUT/'STABLE-SYNC-GATE-PASS.json',dict(checkedUnix=time.time(),progress=progress,
      criterion='three Workers localStep>=33 and installed version>=2; latest completed local update used baseVersion>=2',
      scope='two complete H16 PS cycles followed by a real update with v2; not a guarantee of subsequent stability'))
    stop.wait(30)
 t=threading.Thread(target=watch,daemon=True);t.start()
 try:rc=c.run()
 finally:stop.set();t.join(timeout=5)
 raise SystemExit(rc)
if __name__=='__main__':main()
