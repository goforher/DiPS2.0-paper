"""MuXi-only, owned-container supervisor. Six hours includes smoke and teardown."""
import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

ROOT=Path('/data/di-ps/overnight-20261202/qwen3-32b-performance-20261208')
lock=(ROOT/'supervisor.lock').open('w')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def atomic(path,obj):
    tmp=path.with_suffix('.new');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)
def status(phase,**kw):
    value=dict(phase=phase,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw)
    atomic(ROOT/'RUN-STATUS.json',value);print(json.dumps(value),flush=True)
def command(args,**kw):
    return subprocess.run(args,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60,**kw)
def idle():
    r=command(['mx-smi']);(ROOT/'gpu-before.txt').write_text(r.stdout)
    if r.returncode or 'no process found' not in r.stdout:
        raise RuntimeError('C500 allocation is not idle; will not preempt any existing process')
def events(tag):
    p=ROOT/'jobs'/tag/'ps-events.jsonl'
    if not p.exists():return []
    out=[]
    for line in p.read_text().splitlines():
        try:out.append(json.loads(line))
        except json.JSONDecodeError:pass
    return out
def watch(tag,deadline):
    name='dips-qwen32-6h-'+tag
    log=(ROOT/(tag+'-launcher.log')).open('w')
    proc=subprocess.Popen(['bash',str(ROOT/'tools/qwen32-container-host.sh'),'run',tag],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    start=time.monotonic();next_sample=0;stop_sent=False
    try:
        while proc.poll() is None:
            now=time.time()
            if tag=='long-host' and now>=deadline-600 and not (ROOT/'FINAL-HOST-SNAPSHOT-REQUESTED').exists():
                (ROOT/'jobs/long-host/SAVE-MODEL-REQUEST').touch()
                (ROOT/'FINAL-HOST-SNAPSHOT-REQUESTED').touch()
            if now>=deadline-90 and not stop_sent:
                status('STOPPING_AT_BUDGET',tag=tag,deadlineUnix=deadline)
                with (ROOT/'stop.log').open('a') as stoplog:
                    subprocess.Popen(['docker','stop','--time','60',name],stdout=stoplog,stderr=subprocess.STDOUT)
                stop_sent=True
            if now>=deadline:
                command(['docker','kill',name]);proc.wait(timeout=30)
                break
            if now>=next_sample:
                sample=dict(unixTime=now,tag=tag)
                p=ROOT/'jobs'/tag/'runs/worker1/training/progress.json'
                if p.exists():
                    try:sample['progress']=json.loads(p.read_text())
                    except json.JSONDecodeError:pass
                sample['gpu']=command(['mx-smi']).stdout
                sample['memory']=command(['free','-b']).stdout
                sample['containerStats']=command(['docker','stats','--no-stream','--format','{{json .}}',name]).stdout
                with (ROOT/'resources.jsonl').open('a') as f:f.write(json.dumps(sample)+'\n')
                status('SMOKE_RUNNING' if tag=='smoke-host' else 'TRAINING_RUNNING',tag=tag,deadlineUnix=deadline,
                       progress=sample.get('progress'),elapsedSeconds=round(time.monotonic()-start,1))
                next_sample=now+15
            time.sleep(2)
        return proc.returncode,time.monotonic()-start,stop_sent
    finally:
        if proc.poll() is None:
            command(['docker','stop','--time','20',name])
        log.close()

try:
    status('WAITING_FOR_VERIFIED_DOWNLOAD',gpuTrainingStarted=False)
    wait_deadline=time.monotonic()+7200
    while not (ROOT/'DOWNLOAD-READY.json').exists():
        if time.monotonic()>wait_deadline:raise TimeoutError('Download not ready within two-hour preparation window')
        time.sleep(15)
    assert (ROOT/'data/metadata.json').is_file()
    if not (ROOT/'jobs/smoke-host/recipe.json').exists():
        prep=command(['bash',str(ROOT/'tools/qwen32-container-host.sh'),'prepare','smoke-host'])
        (ROOT/'smoke-host-prepare.log').write_text(prep.stdout)
        if prep.returncode:raise RuntimeError('Smoke configuration rejected; see smoke-host-prepare.log')
    idle()
    started=time.time()
    deadline=json.loads((ROOT/'BUDGET.json').read_text())['deadlineUnix']
    assert (ROOT/'HOST-MOMENTS-REGRESSION-PASS.json').is_file(), 'Numerical gate missing'
    if deadline-started < 1800: raise RuntimeError('Insufficient original budget for retry')
    with (ROOT/'deadline-host.log').open('w') as f:
        subprocess.Popen(['python3',str(ROOT/'tools/qwen32-deadline.py')],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    rc,smoke_time,stopped=watch('smoke-host',min(deadline,started+3600))
    if rc!=0 or stopped:raise RuntimeError('Host-moment smoke did not pass; inspect worker.log and return code; long run not started')
    ranks=[]
    for rank in range(8):
        p=ROOT/'jobs/smoke-host/runs/worker1/training'/f'rank-{rank}.json'
        row=json.loads(p.read_text())
        assert row['localStep']==3 and row['completedVersion']==3
        assert len(row['steps'])==3 and all(math.isfinite(x['loss']) for x in row['steps'])
        assert row['steps'][2]['baseVersion']==2
        assert row['validation'] and all(math.isfinite(x['loss']) for x in row['validation'])
        ranks.append(row)
    published=[x for x in events('smoke-host') if x['event']=='published']
    assert [x['version'] for x in published]==[1,2,3]
    atomic(ROOT/'SMOKE-HOST-PASS.json',dict(ranks=8,versions=[1,2,3],thirdStepUsesV2=True,
         losses=[x['loss'] for x in ranks[0]['steps']],seconds=smoke_time,
         maxCudaReservedBytes=max(x['maxCudaReservedBytes'] for x in ranks),
         note='Existing transport verifies frame integrity; no full optimizer-state oracle for new target.'))
    local=statistics.median(x['seconds'] for x in ranks[0]['steps'])
    # Conservative throughput estimate includes init/validation and smoke sync overhead.
    sync_and_misc=max(0,smoke_time/3-local)
    cycle=16*local+sync_and_misc+30
    if deadline-time.time()<900:raise RuntimeError('Insufficient remaining budget after smoke; no long run')
    rounds=max(1,int((deadline-time.time()-600)/cycle))
    steps=16*rounds
    prep=command(['bash',str(ROOT/'tools/qwen32-container-host.sh'),'prepare','long-host',str(steps)])
    (ROOT/'long-host-prepare.log').write_text(prep.stdout)
    if prep.returncode:raise RuntimeError('Long-run config rejected')
    idle()
    atomic(ROOT/'LONG-HOST-PLAN.json',dict(steps=steps,H=16,smokeMedianLocalSeconds=local,
         conservativeCycleSeconds=cycle,deadlineUnix=deadline,note='Fresh same checkpoint and clean PS; hard budget independent of step estimate'))
    rc,elapsed,stopped=watch('long-host',deadline)
    status('BUDGET_STOPPED' if stopped else ('COMPLETED' if rc==0 else 'TRAINING_FAILED'),
           returnCode=rc,longSeconds=elapsed,deadlineUnix=deadline)
except Exception as e:
    status('BLOCKED_OR_FAILED',error=repr(e))
    raise
