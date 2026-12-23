"""Prepare (never launch) the historical sequential 30B three-step local PS run.
Run inside the approved worker runtime with PYTHONPATH pointing at a frozen
215c5c6 source copy plus modern-sequential-common-sgd0.patch. This script creates
a new run directory and changes only its generated configuration.
"""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys
p=argparse.ArgumentParser()
p.add_argument('--source',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--model',type=Path,required=True)
p.add_argument('--data',type=Path,required=True)
p.add_argument('--devices',required=True,help='Exactly eight already allocated GPUs; preparing does not reserve them')
p.add_argument('--learning-rate',type=float,required=True)
p.add_argument('--observer-tools',type=Path,required=True,help='Directory containing modern_observer.py and observer_site/sitecustomize.py')
p.add_argument('--seed',type=int,default=20260923)
p.add_argument('--sequence',type=int,default=128)
p.add_argument('--accumulation',type=int,default=4)
a=p.parse_args();src=a.source.resolve();out=a.output.resolve()
devices=[int(v) for v in a.devices.split(',')]
if len(devices)!=8 or len(set(devices))!=8: p.error('requires eight distinct devices for PP4 DP2 EP2 TP1')
if out.exists():p.error('output must be a new directory; never reuse PS state')
import numpy as np
shared=np.load(a.data.resolve()/'train.npz',allow_pickle=False)
assert set(shared.files)=={'tokens','masks'},'paired input must use only tokens/masks'
assert shared['tokens'].shape[0]>=24 and shared['tokens'].shape[1]==a.sequence+1
assert shared['masks'].shape==(shared['tokens'].shape[0],a.sequence)
assert np.isin(shared['masks'],[0,1]).all()
counts=shared['masks'][:24].sum(axis=1)
assert (counts>0).all() and (counts==counts[0]).all(),'unequal supervision breaks old/new loss equivalence'
shared_values={k:hashlib.sha256(np.ascontiguousarray(shared[k][:24]).tobytes()).hexdigest() for k in ['tokens','masks']}
shared.close()
env=dict(os.environ,PYTHONPATH=str(src/'src'))
cmd=[sys.executable,str(src/'example/qwen3-30b-a3b/run.py'),'--prepare-only','--output',str(out),'--model',str(a.model.resolve()),'--data',str(a.data.resolve()),'--tp','1','--pp','4','--dp','2','--ep','2','--cp','1','--attention-backend','local','--steps','3','--sync-steps','1','--sequence',str(a.sequence),'--accumulation',str(a.accumulation)]
subprocess.run(cmd,env=env,check=True)
def read(f):return json.loads((out/f).read_text())
def write(f,v):(out/f).write_text(json.dumps(v,indent=2)+'\n')
master=read('master.json');master['parameterDtype']='FLOAT32'
master['workers'][0].update(allowTF32=False,learningRate=a.learning_rate,seed=a.seed,attentionBackend='local')
write('master.json',master)
worker=read('worker1.json');worker.update(gpuDevices=devices,requireIdleGpu=True,verifyStateDigest=True);write('worker1.json',worker)
launch=read('launch.json')
observer_tools=a.observer_tools.resolve()
assert (observer_tools/'modern_observer.py').is_file()
assert (observer_tools/'observer_site/sitecustomize.py').is_file()
observer_env={'PYTHONPATH':os.pathsep.join([str(observer_tools/'observer_site'),str(observer_tools),str(src/'src')]),'DIPS_MODERN_OBSERVER_DIR':str(out/'observer')}
for node in launch['nodes']:
    node['commandPrefix']=['env',*[k+'='+v for k,v in observer_env.items()],sys.executable]
write('launch.json',launch)
assert all(n['host']=='local' for n in launch['nodes'])
assert master['listen'].startswith('127.0.0.1:')
for f in ['admin.json','ps0.json','worker1.json']:
    c=read(f);assert c['master'].startswith('127.0.0.1:')
    for k in ['listen','advertise']:
        if k in c:assert c[k].startswith('127.0.0.1:')
assert not master.get('durableCheckpoint')
receipt={'status':'PREPARED_NOT_STARTED','source':str(src),'baseline':'215c5c6','common_prerequisite':'modern-sequential-common-sgd0.patch','prepare_argv':cmd,'source_train_worker_sha256':hashlib.sha256((src/'src/di_ps/training/tp_run_worker.py').read_bytes()).hexdigest(),'config_sha256':{f:hashlib.sha256((out/f).read_bytes()).hexdigest() for f in ['master.json','ps0.json','worker1.json','launch.json']},'data_sha256':hashlib.sha256((out/'data/train.npz').read_bytes()).hexdigest(),'shared_first24_value_hashes':shared_values,'observer_environment':observer_env,'observer_status':'DRAFT_NOT_DYNAMICALLY_VALIDATED','input_description':'shared pretokenized input; target tokenizer identity must be independently verified','router_aux':'retain checkpoint coefficient; new effective coefficient is source/DP; equal-supervision loss scaling reviewed separately','recipe':{'precision':'FP32 parameters/compute/PS; TF32 disabled','optimizer':'SGD momentum0 weight_decay0; constant LR','local_gradient_clip':'none; match legacy clip-grad0','tp':1,'pp':4,'dp':2,'ep':2,'etp':1,'cp':1,'steps':3,'stepsPerSync':1,'microbatch':1,'accumulation':a.accumulation,'globalExamplesPerStep':2*a.accumulation,'sourceCheckpoint':str(a.model.resolve()),'outerPSRule':'must verify existing production PS defaults against legacy before launch'},'reservation_notice':'This script neither reserves nor launches GPUs. Reconfirm ownership/free state before launch.','launch_argv':[sys.executable,'-m','di_ps.distributed','launch','--plan',str(out/'launch.json')],'launch_environment':{'PYTHONPATH':str(src/'src')}}
write('paired-preparation.json',receipt);print(json.dumps(receipt,indent=2))
