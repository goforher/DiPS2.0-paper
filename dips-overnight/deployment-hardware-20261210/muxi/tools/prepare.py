"""Fresh role identities and durable native async jobs on the known C500 layout."""
import json
import os
import secrets
import sys
import uuid
from pathlib import Path
from di_ps.distributed.async_rounds import validate_config
from di_ps.metadata.migrations import migrate

base = Path("/data/di-ps/deployment-hardware-20261210-mx1")
tag, worker_count, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
role_io_timeout = int(sys.argv[4]) if len(sys.argv) > 4 else 0
job = base/"jobs"/tag
job.mkdir(mode=0o700,parents=True,exist_ok=False)
template = Path("/template")
read = lambda name: json.loads((template/(name+".json")).read_text())
def save(name, obj):
    (job/(name+".json")).write_text(json.dumps(obj,indent=2)+"\n")
workers = ["worker1","worker2"][:worker_count]
master = read("master")
master.pop("canonicalCheckpoint",None)
master.update(jobId=uuid.uuid4().hex, steps=steps, stepsPerSync=1,
    workers=master["workers"][:worker_count], parameterDtype="FLOAT32",
    listen="127.0.0.1:53641", psOptimizer={"name":"candidate"},
    outerAggregation={"format":"bounded-stale-async-v1","maxStaleness":0,"serverLearningRate":0.5,
                      "stalenessDecay":1.0,"timeoutMs":300000},
    database={"dsnFile":str(base/"control/database.dsn"),"schema":"mx_"+uuid.uuid4().hex,"leaseSeconds":120},
    checkpoint={"everySyncRounds":steps,"timeoutSeconds":1800})
master["credentials"]={k:v for k,v in master["credentials"].items() if k=="admin" or k=="ps:ps0" or k.removeprefix("worker:") in workers}
for worker in master["workers"]:
    worker.update(optimizerMode="replicated", overlapGradReduce=False, overlapParamGather=False)
validate_config(master)
for name in master["credentials"].values():
    f=job/name
    with os.fdopen(os.open(f,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),"w") as stream:
        stream.write(secrets.token_hex(32)+"\n")
for migration in sorted(Path("/migrations").glob("*.sql")):
    migrate((base/"control/database.dsn").read_text().strip(),migration,schema=master["database"]["schema"])
save("master",master)
for role in ["admin","ps0",*workers]:
    config=read(role)
    config["master"]="127.0.0.1:53641"
    if role_io_timeout and role != "admin":
        config["ioTimeoutSeconds"] = role_io_timeout
    if role=="ps0":
        config.update(listen="127.0.0.1:53642",advertise="127.0.0.1:53642",aggregationBuffer="reuse")
    save(role,config)
plan=read("launch")
plan['nodes']=[n for n in plan['nodes'] if n['role']!='worker' or n['name'] in workers]
for n in plan['nodes']:
    n['cwd']=str(job)
    n['commandPrefix']=[sys.executable]
plan.update(startupTimeoutSeconds=180,cleanupTimeoutSeconds=65)
save("launch",plan)
print(job,master["jobId"],flush=True)
