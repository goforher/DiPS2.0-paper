#!/usr/bin/env python3
"""Run isolated component checks on MuXi, never exposing accelerator devices."""
import argparse
import datetime
import hashlib
import json
import subprocess
from pathlib import Path

ap=argparse.ArgumentParser()
ap.add_argument('--pp',type=int,choices=[1,2],required=True)
ap.add_argument('--tag',required=True)
a=ap.parse_args()
assert a.tag.replace('-','').isalnum()
r=Path(__file__).resolve().parent
result_dir='results-'+a.tag
(r/result_dir).mkdir(exist_ok=False)
name='dips-moe-boundary-'+a.tag
cmd=['docker','run','--pull','never','--network','none','--init','--rm','--name',name,
     '--label','dips.experiment=moe-proof-20261210','--cpus','6','--memory','16g',
     '--pids-limit','256','--shm-size','2g','--user','1001:1001','--read-only',
     '--tmpfs','/tmp:rw,size=536870912','--mount',f'type=bind,src={r},dst=/trial',
     '--mount','type=bind,src=/opt/mxdriver,dst=/opt/mxdriver,readonly',
     '-e','CUDA_VISIBLE_DEVICES=','-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1',
     '-e','MKL_NUM_THREADS=1','-e','GLOO_SOCKET_IFNAME=lo','-e','PYTHONDONTWRITEBYTECODE=1',
     '-e','HOME=/tmp','-e',f'MOE_TEST_PP={a.pp}','-e',f'RESULT_SUBDIR={result_dir}',
     '-e','LD_LIBRARY_PATH=/opt/mxdriver/lib:/opt/maca/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib',
     '--entrypoint','/opt/di-ps-venv/bin/python',
     'sha256:912c1213ff84d82807907cf82690e6eef9ffdee1e2303c15bfeb3b6081d3f53d',
     '-m','torch.distributed.run','--nnodes=1','--nproc_per_node=4','--node_rank=0',
     '--rdzv_backend=static','--master_addr=127.0.0.1','--master_port=29589',
     '/trial/boundary_regression_v2.py']
meta={'start_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'command':cmd,
      'gpu_devices_exposed':False,
      'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in r.iterdir() if p.is_file() and p.suffix in ('.py','.json')
                      and not p.name.startswith('run1')}}
(r/(a.tag+'-launch.json')).write_text(json.dumps(meta,indent=2))
with (r/(a.tag+'.log')).open('x') as log:
    try:
        p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=300)
        meta['returncode']=p.returncode
    except subprocess.TimeoutExpired:
        subprocess.run(['docker','stop','-t','5',name],capture_output=True)
        meta['timeout']=True
meta['end_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
(r/(a.tag+'-status.json')).write_text(json.dumps(meta,indent=2))
print(json.dumps({k:v for k,v in meta.items() if k not in ('command','input_sha256')}))
print((r/(a.tag+'.log')).read_text()[-7000:])
raise SystemExit(meta.get('returncode',1))
