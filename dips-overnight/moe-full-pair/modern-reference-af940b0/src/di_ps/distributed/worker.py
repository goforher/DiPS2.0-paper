"""One node-local Worker supervisor, independent of PS/Master placement."""

import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

from di_ps.distributed.common import atomic_json, endpoint, local_path, read_json, terminate_group
from di_ps.distributed.node import NodeSession
from di_ps.training.parallel_layout import expert_tensor_size, parallel_sizes, world_size


def idle_gpus(devices: list[int]) -> None:
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"], text=True
    )
    mapping = dict(tuple(part.strip() for part in line.split(",")) for line in raw.splitlines())
    if any(str(index) not in mapping for index in devices):
        raise ValueError("selected GPU index unavailable")
    selected = {mapping[str(index)] for index in devices}
    active = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    if any(line.split(",")[0].strip() in selected for line in active.splitlines()):
        raise RuntimeError("selected GPUs are busy; no existing process was stopped")


def run(path: Path, *, run_id: str | None = None) -> int:
    config = read_json(path)
    if run_id:
        config["_runId"] = run_id
    devices = config["gpuDevices"]
    if (
        not isinstance(devices, list)
        or any(type(n) is not int or n < 0 for n in devices)
        or len(devices) not in (1, 2, 4, 8)
        or len(set(devices)) != len(devices)
    ):
        raise ValueError("gpuDevices must select distinct local devices (TP*PP*DP*CP = 1/2/4/8)")
    backend = config.get("backend", "megatron")
    if backend not in ("megatron", "protocol-probe"):
        raise ValueError("unsupported Worker backend")
    output = local_path(path, config["output"])
    output.mkdir(parents=True, exist_ok=False)
    local_topology = dict(config, tensorParallelSize=config.get("tensorParallelSize", len(devices)))
    tp, pp, dp, ep, cp = parallel_sizes(local_topology)
    if tp * pp * dp * cp != len(devices):
        raise ValueError("gpuDevices count must equal TP*PP*DP*CP")
    session = NodeSession(
        path,
        config,
        {
            "tp": tp,
            "pp": pp,
            "dp": dp,
            "ep": ep,
            "etp": expert_tensor_size(local_topology),
            "cp": cp,
            "worldSize": len(devices),
            "backend": backend,
        },
    )
    process, completed, assignment = None, False, None
    private = output / ".session.json"
    code = 1
    try:
        session.start()
        session.phase = "WAITING"
        while not session.stop.is_set():
            assignment = session.response.get("assignment")
            if assignment is not None:
                break
            session.stop.wait(0.2)
        if session.stop.is_set():
            return 0
        assert assignment is not None
        if parallel_sizes(assignment) != (tp, pp, dp, ep, cp) or expert_tensor_size(
            assignment
        ) != expert_tensor_size(local_topology):
            raise ValueError("assignment TP/PP/DP/EP/CP differs from selected devices")
        training = assignment["training"]
        if training.get("backend", "megatron") != backend:
            raise ValueError("Worker backend differs from job")
        data = local_path(path, config["datasetDirectory"])
        if not (data / "train.npz").is_file():
            raise FileNotFoundError(data / "train.npz")
        host, port = endpoint(assignment["ps"])
        manifest = dict(
            assignment,
            host=host,
            port=port,
            output=str(output / "training"),
            dataDirectory=str(data),
            transport="pipeline",
            accumulatorDtype="FLOAT32",
            startingVersion=0,
            resumeGeneration=None,
            checkpointStaging=None,
            verifyStateDigest=config.get("verifyStateDigest", False),
            ioTimeoutSeconds=config.get("ioTimeoutSeconds", 1800),
            sequenceLength=training["sequenceLength"],
            accumulation=training["gradientAccumulationSteps"],
            microBatchSize=training["microBatchSize"],
            learningRate=training.get("learningRate", 1e-5),
            activationRecomputeLayers=training.get("activationRecomputeLayers", 0),
            allowTF32=training.get("allowTF32", False),
            attentionBackend=training.get("attentionBackend", "local"),
            moeExpertBackend=training.get("moeExpertBackend", "sequential"),
            moeTokenDispatcher=training.get("moeTokenDispatcher", "allgather"),
            tensorboard=training.get("tensorboard", True),
            seed=training.get("seed", 20260923),
        )
        durable = session.response.get("durableCheckpoint")
        resume = session.response.get("resumeCheckpoint")
        dataset_digest = None
        if durable:
            from di_ps.distributed.checkpoint_files import verify_files

            with (data / "train.npz").open("rb") as stream:
                dataset_digest = hashlib.file_digest(stream, "sha256").hexdigest()
            manifest.update(
                durableCheckpoint=durable,
                targetSteps=assignment["stepsToRun"],
                checkpointRoot=str(output / "checkpoints"),
            )
            if resume:
                if resume["datasetDigest"] != dataset_digest:
                    raise ValueError("resume dataset differs from committed data")
                verify_files(resume["root"], resume["files"])
                manifest.update(
                    startingVersion=resume["version"],
                    resumeGeneration=resume["root"],
                    expectedProgress={
                        k: resume[k] for k in ("localStep", "exampleCursor", "version")
                    }
                    if "localStep" in resume
                    else dict(
                        localStep=resume["step"],
                        exampleCursor=resume["exampleCursor"],
                        version=resume["version"],
                    ),
                    resumeRoundTokens=resume["roundTokens"],
                    resumedStep=resume["step"],
                    resumeStepsAreTotal=True,
                )
        atomic_json(private, manifest, private=True)
        atomic_json(output / "assignment.json", {k: v for k, v in manifest.items() if k != "token"})
        if backend == "megatron":
            if config.get("requireIdleGpu", True):
                idle_gpus(devices)
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={len(devices)}",
                "--module",
                "di_ps.training.tp_run_worker",
            ]
        else:
            command = [sys.executable, "-m", "di_ps.distributed.probe_worker"]
        env = dict(
            os.environ,
            DI_PS_TRAIN_MANIFEST=str(private),
            CUDA_VISIBLE_DEVICES=",".join(map(str, devices)),
            OMP_NUM_THREADS="1",
            CUDA_DEVICE_MAX_CONNECTIONS="1",
            DI_PS_SUPERVISOR_PID=str(os.getpid()),
        )
        if backend == "protocol-probe":
            env["CUDA_VISIBLE_DEVICES"] = ""
        with (output / "worker.log").open("w") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "di_ps.distributed.child", *command],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            session.phase = "TRAINING"
            deadline = time.monotonic() + config.get("timeoutSeconds", 43200)
            sent_checkpoint = None
            while process.poll() is None and not session.stop.wait(0.2):
                ready = output / "training/checkpoint-ready.json"
                if durable and ready.exists():
                    receipt = read_json(ready)
                    step = receipt["step"]
                    if step != sent_checkpoint:
                        verify_files(receipt["root"], receipt["files"], checksum=False)
                        receipt["datasetDigest"] = dataset_digest
                        session.phase = "CHECKPOINTING"
                        session.request("checkpoint", {"receipt": receipt})
                        sent_checkpoint = step
                    if session.response.get("durableStep", -1) >= step:
                        atomic_json(
                            output / f"training/checkpoint-release-{step}.json",
                            {"step": step, "version": receipt["version"]},
                        )
                        session.phase = "TRAINING"
                if time.monotonic() > deadline:
                    raise TimeoutError("Worker training timeout")
            if session.stop.is_set():
                terminate_group(process)
                code = 0 if not session.failure else 1
            elif process.returncode:
                raise RuntimeError("Worker child failed; see worker.log")
            else:
                records = [
                    read_json(output / "training" / f"rank-{rank}.json")
                    for rank in range(world_size(assignment))
                ]
                expected_version = assignment["stepsToRun"] // assignment["stepsPerSync"]
                if any(
                    r["localStep"] != assignment["stepsToRun"]
                    or r["completedVersion"] != expected_version
                    for r in records
                ):
                    raise ValueError("rank completion records disagree with assignment")
                session.phase = "FINISHED"
                session.request(
                    "finished", {"localStep": assignment["stepsToRun"], "version": expected_version}
                )
                completed, code = True, 0
    except Exception as exc:
        if session.coordinated_stop():
            code = 0
        else:
            session.failure = type(exc).__name__ + ": " + str(exc)
            print("Worker error:", session.failure, flush=True)
    finally:
        session.phase = "CLEANUP"
        if process is not None:
            terminate_group(process, grace=2)
        private.unlink(missing_ok=True)
        atomic_json(
            output / "result.json",
            {
                "status": "COMPLETED"
                if completed
                else ("FAILED" if session.failure else "STOPPED"),
                "workerId": assignment["workerId"] if assignment else None,
                "backend": backend,
                "failure": session.failure,
                "reason": session.reason,
                "childExitCode": process.returncode if process is not None else None,
                "resourcesReleased": True,
                "formalMetadataCommit": bool(session.response.get("durableCheckpoint")),
                "durableStep": session.response.get("durableStep"),
            },
        )
        session.close()
    return code
