"""Prepare small native calibration and NPU jobs on laboratory hosts."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import secrets
import sys
import uuid

ROOT = Path("/assets/placement-native-q3-1210-v1")
PILOT = Path("/assets/paper-huawei-20261210.MPCzYP/pilot")
HUAWEI = "10.201.20.35"
MUXI = "10.201.6.9"
PORT = 44380


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2))


def model(source):
    import struct

    path = ROOT / "model"
    if not path.exists():
        spec = importlib.util.spec_from_file_location("prepare", source / "example/megatron-platforms/prepare.py")
        prepare = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prepare)
        options = dict(pp=1,tp=4,dp=1,ep=1,etp=4,cp=1,microBatchSize=1,gradientAccumulationSteps=1)
        prepare.tiny_source(path, dict(tinyFamily="dense", workers=[options, options.copy()],
                                       sequenceLength=32, seed=42, moeTokenDispatcher="allgather",
                                       sequenceParallel=None))
    raw = (path / "model.safetensors").read_bytes()
    size = struct.unpack_from("<Q",raw)[0]
    header = json.loads(raw[8:8+size])
    data = memoryview(raw)[8+size:]
    evidence = {k:dict(shape=v["shape"],dtype=v["dtype"],
                       sha256=hashlib.sha256(data[slice(*v["data_offsets"])]).hexdigest())
                for k,v in sorted(header.items()) if k!="__metadata__"}
    write(ROOT / "model-digests.json", evidence)


def prepare(tag, mode, arm):
    os.umask(0o077)
    job = ROOT / tag
    job.mkdir()
    m = read(PILOT / "master.json")
    worker1 = m["workers"][0]
    if mode == "probe":
        worker1.update(backend="protocol-probe", platform="cpu", probeStepDelaySeconds=0.045)
    worker2 = {**copy.deepcopy(worker1), "id":"worker2"}
    creds = {n:f"{n.split(':')[-1]}.token" for n in ("admin","ps:ps0","ps:ps1","worker:worker1","worker:worker2")}
    for f in creds.values():
        (job/f).write_text(secrets.token_hex(32) + "\n")
    m.update(jobId=uuid.uuid4().hex, listen=f"0.0.0.0:{PORT}", workers=[worker1,worker2],
             steps=18, stepsPerSync=1, psIds=["ps0","ps1"], credentials=creds,
             joinTimeoutSeconds=120, leaseSeconds=30, stopGraceSeconds=20)
    write(job/"master.json", m)
    for i in range(1,3):
        c = read(PILOT / f"worker{i}.json")
        c.update(master=f"{HUAWEI}:{PORT}", output=f"runs/worker{i}", tokenFile=f"worker{i}.token",
                 gpuDevices=list(range((i-1)*4, i*4)), timeoutSeconds=300)
        if mode == "probe":
            c.update(backend="protocol-probe", platform="cpu", requireIdleGpu=False)
        write(job / f"worker{i}.json", c)
    for i in range(2):
        host=HUAWEI if i==0 or arm=="AA" else MUXI
        c=read(PILOT/"ps0.json")
        c.update(master=f"{HUAWEI}:{PORT}", listen=f"0.0.0.0:{PORT+i+1}", advertise=f"{host}:{PORT+i+1}",
                 modelDirectory=str(ROOT/"model"), output=f"runs/ps{i}", tokenFile=f"ps{i}.token")
        write(job/f"ps{i}.json",c)


def master(job):
    from di_ps.distributed.master import Coordinator
    from di_ps.distributed.cli import main
    from placement_clock import install_master_timing
    install_master_timing(Coordinator, ROOT, force=True)
    sys.argv = ["di_ps.distributed","master","--config","master.json","--run-id",job]
    main()


if __name__ == "__main__":
    if sys.argv[1]=="model":
        model(Path(sys.argv[2]))
    elif sys.argv[1]=="prepare":
        prepare(*sys.argv[2:])
    elif sys.argv[1]=="master":
        master(sys.argv[2])
