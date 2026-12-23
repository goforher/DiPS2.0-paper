"""Coordinate private experiment processes from the MetaX host."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid

B = "placement-native-q3-1210-v1"
ROOT = {"H":"/mnt/k8s/di-ps/"+B, "M":"/data/di-ps/"+B}
CROOT = "/assets/"+B
FROZEN = {"H":"/assets/paper-huawei-20261210.MPCzYP/authorized-kit/frozen", "M":CROOT+"/frozen"}
HOSTSOURCE = {"H":"/mnt/k8s/di-ps/paper-huawei-20261210.MPCzYP/authorized-kit/frozen", "M":ROOT["M"]+"/frozen"}
CPU_IMAGES={"H":"sha256:4782c65a3390305b1465b3e81e5553dd24463da28e8fd305d4e9c049b28d9bba","M":"sha256:2e3bdad388e0bf5dfbc763c0fb21e2fc2b4464da723dc66552b4755941fdc42e"}
PY = "/opt/di-ps-venv/bin/python"
SSH=["ssh","-o","BatchMode=yes","-o","StrictHostKeyChecking=yes","root@10.201.20.35"]
TEMPLATE={"H":"dips-packages-ascend-full-v2", "M":"dips-packages-metax-full-v2"}
ENV=["-e","OMP_NUM_THREADS=1","-e","OPENBLAS_NUM_THREADS=1","-e","PYTHONDONTWRITEBYTECODE=1"]


def cmd(node, argv):
    return argv if node=="M" else [*SSH, shlex.join(argv)]


def do(node, argv, **kwargs):
    return subprocess.run(cmd(node,argv),check=True,stdout=subprocess.PIPE,**kwargs).stdout


def docker(node):
    return (["sudo","-n"] if node=="M" else [])+["docker"]


def runner(node, container, cwd=None):
    path = FROZEN[node]+"/src"
    if node=="H":
        path += ":/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe:/usr/local/Ascend/ascend-toolkit/latest/opp/op_impl/built-in/ai_core/tbe"
    return [*docker(node),"exec",*ENV,"-e","PYTHONPATH="+path,
            "-e","DI_PS_MEGATRON_SOURCE=/assets/megatron-runtime/upstream-d580efc",
            "-e","DI_PS_MEGATRON_DETERMINISTIC=1","-e","HCCL_BUFFSIZE=64",
            "-w",cwd or CROOT,container,PY]


def make_ps(node, shard, tag):
    name=f"dep-shard-{tag}-{shard}"
    run=uuid.uuid4().hex
    cores = ("186-187" if shard==0 else "188-189") if node=="H" else "154-155"
    lip = "10.201.20.35" if node=="H" else "10.201.6.9"
    port=44381+shard
    args=[*docker(node),"run","-d","--rm","--pull","never","--name",name,
          "--label","dips.placement.owned="+run, "--network","bridge",
          "-p",f"{lip}:{port}:{port}/tcp","--cpuset-cpus",cores,"--cpus","2","--memory","2g",
          "--mount",f"type=bind,src={ROOT[node]},dst={CROOT}",
          "--mount",f"type=bind,src={HOSTSOURCE[node]},dst={FROZEN[node]},readonly",
          "--entrypoint","/bin/sleep",CPU_IMAGES[node],"480"]
    cid=do(node,args).decode().strip()
    inspect=json.loads(do(node,[*docker(node),"inspect",cid]))[0]
    assert inspect["Config"]["Labels"]["dips.placement.owned"]==run
    assert inspect["HostConfig"]["NetworkMode"]=="bridge"
    pid=str(inspect["State"]["Pid"])
    # The two shapers act on private container eth0 only. The caller never
    # changes a physical NIC, default bridge, host qdisc or another tenant.
    assert do(node,["readlink","/proc/self/ns/net"]) != do(node,([ "sudo","-n"] if node=="M" else [])+["readlink",f"/proc/{pid}/ns/net"])
    tc=([ "sudo","-n"] if node=="M" else [])+["nsenter","-t",pid,"-n","tc"]
    try:
        do(node,tc+["qdisc","add","dev","eth0","root","tbf","rate","200mbit","burst","512kb","latency","50ms"])
        do(node,tc+["qdisc","add","dev","eth0","handle","ffff:","ingress"])
        do(node,tc+["filter","add","dev","eth0","parent","ffff:","protocol","all","u32","match","u32","0","0",
                    "police","rate","200mbit","burst","512kb","drop","flowid",":1"])
        filters=do(node,tc+["-s","filter","show","dev","eth0","parent","ffff:"]).decode()
        qdisc=do(node,tc+["-s","qdisc","show","dev","eth0"]).decode()
        assert "200Mbit" in filters and "200Mbit" in qdisc, (filters,qdisc)
        limits={"cpuset":inspect["HostConfig"]["CpusetCpus"],"nanoCpus":inspect["HostConfig"]["NanoCpus"],
                "memory":inspect["HostConfig"]["Memory"],"machine":do(node,["hostname"]).decode().strip(),
                "namespaceQdisc":qdisc,"namespaceIngress":filters}
        return name,cid,limits
    except Exception:
        do(node,[*docker(node),"stop","-t","2",cid])
        raise


def run_trial(tag, mode, arm):
    out=Path(ROOT["M"])/"evidence"/tag
    out.mkdir(parents=True)
    runid=uuid.uuid4().hex
    hwjob=ROOT["H"]+"/"+tag
    cjob=CROOT+"/"+tag
    do("H",runner("H",TEMPLATE["H"])+[CROOT+"/tools/job.py","prepare",tag,mode,arm])
    if arm=="AB":
        Path(ROOT["M"],tag).mkdir(mode=0o700)
        for f in ("ps1.json","ps1.token"):
            payload=do("H",["cat",hwjob+"/"+f])
            target=Path(ROOT["M"],tag,f)
            target.touch(mode=0o600)
            target.write_bytes(payload)
    children=[]
    handles=[]
    receipts={}
    def start(node,argv,label):
        stream=(out/(label+".log")).open("wb")
        handles.append(stream)
        children.append(subprocess.Popen(cmd(node,argv),stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT))

    try:
        for i in range(2):
            where="M" if i==1 and arm=="AB" else "H"
            name,cid,receipt=make_ps(where,i,tag)
            receipts[str(i)]=[where,name,cid,receipt]
        (out/"limits.json").write_text(json.dumps(receipts,indent=2))
        start("H",runner("H",TEMPLATE["H"],cjob)+[CROOT+"/tools/job.py","master",runid],"master")
        for _ in range(35):
            if subprocess.run(cmd("H",["test","-s",hwjob+"/runtime-session.json"]),stdout=subprocess.DEVNULL).returncode==0:
                break
            if children[0].poll() is not None:
                raise RuntimeError("master exited during initialization")
            time.sleep(.3)
        for i,(node,name,*_) in enumerate(receipts.values()):
            start(node,runner(node,name,cjob)+["-m","di_ps.distributed","ps","--run-id",runid,"--config",f"ps{i}.json"],f"ps{i}")
        for i in range(1,3):
            start("H",runner("H",TEMPLATE["H"],cjob)+["-m","di_ps.distributed","worker","--run-id",runid,"--config",f"worker{i}.json"],f"worker{i}")
        deadline=time.monotonic()+240
        while any(c.poll() is None for c in children):
            if time.monotonic()>deadline: raise TimeoutError(tag)
            time.sleep(.5)
        status=[c.poll() for c in children]
        if any(status): raise RuntimeError(f"{tag}: role exit codes {status}")
        state=json.loads(do("H",["cat",hwjob+"/state/master.json"]))
        assert state["status"]=="SUCCEEDED" and not state["unconfirmedCleanup"], state.get("reason")
        commits=[e for e in state["events"] if e["event"]=="global-round-committed"]
        assert len(commits)==json.loads(do("H",["cat",hwjob+"/master.json"]))["steps"]
        admission=next(e for e in state["events"] if e["event"]=="running")
        admitted=admission["placementMonotonicNs"]
        slim={"tag":tag,"mode":mode,"arm":arm,"runId":runid,"status":state["status"],"confirmedCleanup":True,
              "psIds":state["psIds"],"partitionDigest":state["partitionDigest"],"runningNs":admitted,
              "predictionDigestAtAdmission":admission.get("placementPredictionDigest"),
              "commits":[{k:e[k] for k in ("version","psIds","partitionDigest","contributionTokens","placementMonotonicNs")} for e in commits]}
        for i in (1,2):
            r=json.loads(do("H",["cat",hwjob+f"/runs/worker{i}/training/rank-0.json"]))
            slim[f"worker{i}"]={"backend":r.get("backend"), "localStep":r["localStep"],"version":r["completedVersion"],
                                 "stepTokens":[x["supervisedTokens"] for x in r["steps"]]}
        (out/"measurement.json").write_text(json.dumps(slim,indent=2))
    finally:
        for node,name,cid,_ in receipts.values():
            subprocess.run(cmd(node,[*docker(node),"stop","-t","2",cid]),stdout=subprocess.DEVNULL)
        for c in children:
            if c.poll() is None: c.terminate()
        for stream in handles: stream.close()


if __name__=="__main__":
    os.umask(0o077)
    mode,tag,arm=sys.argv[1:]
    run_trial(tag,mode,arm)
