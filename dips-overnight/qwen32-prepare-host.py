"""Inside isolated container: generate only loopback Master/PS/Worker configs."""
import json
import sys
import subprocess
from pathlib import Path
from di_ps.distributed.common import atomic_json
from di_ps.distributed.backend_options import validate_backend_capabilities
from di_ps.backends.worker_backend import validate_model_execution
from di_ps.platform.worker_image import validate_image_policy

tag=sys.argv[1]
assert tag in ('smoke-host','long-host')
job=Path('/trial/jobs')/tag
cli=[sys.executable,'-m','di_ps.distributed']
assert not (job/'launch-logs').exists(), 'Refuse to reuse a launched job'
if not job.exists():
 subprocess.run(cli+['init','--output',str(job),'--workers','1','--ps-count','1','--backend','megatron',
 '--worker-platforms','metax','--tp','8','--pp','1','--dp','1','--compute-dtype','BFLOAT16',
 '--parameter-dtype','BFLOAT16','--optimizer-mode','replicated','--attention-backend','platform-flash',
 '--weight-transport','tcp','--master-host','127.0.0.1','--ps-host','127.0.0.1',
 '--dataset-directory','/trial/data','--model-directory','/trial/model'],check=True)
read=lambda name:json.loads((job/(name+'.json')).read_text())
master,ps,launch,node=map(read,('master','ps0','launch','worker1'))
master['listen']='127.0.0.1:'+master['listen'].rsplit(':',1)[1]
ps['listen']='127.0.0.1:'+ps['listen'].rsplit(':',1)[1]
H=1 if tag=='smoke-host' else 16
master.update(steps=3 if tag=='smoke-host' else int(sys.argv[2]),stepsPerSync=H,leaseSeconds=1800,
              psOptimizer=dict(name='nesterov',lr=0.8,momentum=0.9,clipPseudoGrad=1.0,normThreads=12))
ps.update(sourceLoadWorkers=4,normWorkers=12,memoryBudgetBytes=800*2**30)
worker=master['workers'][0]
worker.update(microBatchSize=1,gradientAccumulationSteps=1,sequenceLength=128,learningRate=1e-5,
              seed=42,overlapGradReduce=False,overlapParamGather=False,activationRecomputeLayers=1,
              tensorboard=True,optimizerOptions={'clipGradNorm':1.0},allowTF32=False,
              validationDataset='validation.npz',validationInterval=H,
              fullValidationInterval=H*16,validationExamples=2 if tag=='smoke-host' else 16)
node.update(gpuDevices=list(range(8)),requireIdleGpu=True,verifyStateDigest=False,timeoutSeconds=21600)
cfg=json.loads(Path('/trial/metadata/config.json').read_text())
validate_backend_capabilities(dict(worker,parameterDtype=master['parameterDtype']))
validate_model_execution(cfg,dict(worker,parameterDtype=master['parameterDtype']))
validate_image_policy(dict(worker,config=cfg))
assert all(n['host']=='local' for n in launch['nodes']) and len(launch['nodes'])==3
assert master['listen'].startswith('127.0.0.1:') and ps['listen'].startswith('127.0.0.1:')
for n in launch['nodes']:
    if n['role']=='ps':n['commandPrefix'].append('/trial/tools/ps_observed.py')
for name,value in [('master',master),('ps0',ps),('launch',launch),('worker1',node)]:atomic_json(job/(name+'.json'),value)
atomic_json(job/'recipe.json',dict(model='Qwen3-32B',tag=tag,workerCount=1,devices=list(range(8)),tp=8,pp=1,dp=1,
    sequenceLength=128,microBatch=1,accumulation=1,stepsPerSync=H,compute='BF16',masterAndMoments='FP32',
    optimizer='GPU FP32 blockwise AdamW with 8 GiB per rank host moment storage',source='source-host-moments; see host-moments.patch',
    noOldNewSpeedupClaim=True,budget='21600 seconds from first GPU smoke container, including smoke and cleanup',
    noDurableResume=True))
subprocess.run(cli+['launch','--dry-run','--plan',str(job/'launch.json')],check=True)
