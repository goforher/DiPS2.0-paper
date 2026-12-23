"""GPU regression: unchanged AdamW arithmetic; mixed host/device moments; PS-style refresh."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import torch
import torch.distributed as dist

torch.cuda.set_device(0)
dist.init_process_group('gloo',init_method='tcp://127.0.0.1:52987',rank=0,world_size=1)
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return mod
original=load('baseline_adam','/trial/optimizer-baseline.py')
changed=load('host_adam','/frozen/src/di_ps/training/device_sharded_adam.py')
audit=[]
functional=changed.adamw
def audited(params,grads,first,second,*args,**kwargs):
    assert all(t.device.type=='cuda' and t.dtype==torch.float32 for seq in (params,grads,first,second) for t in seq)
    audit.append(params[0].numel())
    return functional(params,grads,first,second,*args,**kwargs)
changed.adamw=audited

torch.manual_seed(42)
base=[torch.randn(shape,device='cuda',dtype=torch.bfloat16)*0.01 for shape in ((257,259),(37,41),(17,))]
def make(module,budget):
    os.environ['DI_PS_GPU_ADAM_HOST_MOMENT_BYTES']=str(budget)
    parameters=[torch.nn.Parameter(x.clone()) for x in base]
    for p in parameters:
        p._next_tp_replicated=False;p._next_tp_sum_gradient=False
    opt=module.BF16DeviceShardedAdamW([(f'weight{i}',p) for i,p in enumerate(parameters)],group=dist.group.WORLD,
        tp_group=dist.group.WORLD,exclude_norm_and_bias_decay=False,lr=1e-5,betas=(0.9,0.95),eps=1e-8,weight_decay=0.01)
    opt.block_elements=1024
    return parameters,opt
pa,oa=make(original,0)
pb,ob=make(changed,1024)
assert ob._host_moment_names=={'weight0'}
rows=[]
for step in range(3):
    norms=[]
    for ps,opt in ((pa,oa),(pb,ob)):
        opt.zero_grad()
        for micro in range(2):
            loss=sum((p.float().square().sum()*(step+1)*(micro+1)) for p in ps)
            opt.backward(loss)
        norms.append(opt.finalize_gradients(1.0));opt.step()
    assert norms[0]==norms[1]
    for ea,eb in zip(oa.entries,ob.entries,strict=True):
        assert torch.equal(ea.parameter,eb.parameter)
        assert torch.equal(ea.master,eb.master)
        for key in ('step','exp_avg','exp_avg_sq'):
            assert torch.equal(oa.state[ea.master][key].cpu(),ob.state[eb.master][key].cpu()),key
        for key in ('exp_avg','exp_avg_sq'):
            assert ob.state[eb.master][key].device.type==('cpu' if eb.name=='weight0' else 'cuda')
    # Simulate PS replacing compute weights, including preservation of Adam moments.
    with torch.no_grad():
        for a,b in zip(pa,pb,strict=True):
            value=(a.float()*0.99+0.001).to(torch.bfloat16)
            a.copy_(value);b.copy_(value)
        oa.refresh_master_from_model();ob.refresh_master_from_model()
    rows.append(dict(step=step,gradNorm=norms[0],masterParameterMomentsBitwiseEqual=True,psStyleRefreshEqual=True))
assert len(audit)>3 and 3 in audit # 257*259 has a 3-element tail block
result=dict(passed=True,steps=rows,gpuAdamCalls=len(audit),allAdamInputsCUDAFP32=True,
    hostMomentBytes=ob._host_moment_bytes,mixedHostDeviceMoments=True,accumulation=2,
    note='Small GPU regression, not full 32B optimizer-state oracle; CPU gloo used only for singleton collectives')
Path('/trial/HOST-MOMENTS-REGRESSION-PASS.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
oa.close();ob.close();dist.destroy_process_group()
