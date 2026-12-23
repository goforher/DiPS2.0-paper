"""Executable same-host Megatron TP Worker and TCP PS training lifecycle.

This profile owns one local PS; its durable job checkpoint is distinct from the
PostgreSQL COMMIT protocol. No model/checkpoint is written unless requested.
"""

import importlib.util
import json
import os
import secrets
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from di_ps.contracts.errors import ErrorCode, failure
from di_ps.training.run_checkpoint import begin_checkpoint, load_checkpoint, publish_checkpoint
from di_ps.training.train_config import (
    configuration_digest,
    prepare_configuration,
    read_json,
    read_settings,
    validate_resume_configuration,
)


class _TrainingServer(socketserver.ThreadingTCPServer):
    """Own every accepted socket and join request handlers before PS teardown."""

    daemon_threads = False
    block_on_close = True
    # Rebind after TIME_WAIT, while never allowing two live listeners.
    allow_reuse_address = True
    allow_reuse_port = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._connections: set[socket.socket] = set()
        self._connections_lock = threading.Lock()
        super().__init__(*args, **kwargs)

    def process_request(
        self, request: socket.socket | tuple[bytes, socket.socket], client_address: Any
    ) -> None:
        if not isinstance(request, socket.socket):
            raise TypeError("training server accepts only TCP sockets")
        with self._connections_lock:
            self._connections.add(request)
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.shutdown_request(request)
            raise

    def shutdown_request(self, request: socket.socket | tuple[bytes, socket.socket]) -> None:
        if not isinstance(request, socket.socket):
            raise TypeError("training server accepts only TCP sockets")
        try:
            super().shutdown_request(request)
        finally:
            with self._connections_lock:
                self._connections.discard(request)

    def disconnect_clients(self) -> None:
        with self._connections_lock:
            for connection in self._connections:
                try:
                    connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass


def _stop_server(server: _TrainingServer, thread: threading.Thread | None) -> None:
    if thread is not None and thread.is_alive():
        server.shutdown()
    # Native operations retain PS storage until each handler really completes.
    # Socket shutdown releases handlers waiting on abandoned Worker connections.
    server.disconnect_clients()
    server.server_close()
    if thread is not None:
        thread.join()


def _terminate_worker(process: subprocess.Popen[bytes] | None) -> None:
    if process is None:
        return
    # Even a failed torchrun leader may leave ranks alive in its owned group.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    if process.poll() is None:
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def _json_file(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run_training(
    *,
    config: Path | None,
    resume: Path | None,
    output: Path,
    steps: int,
    checkpoint_dir: Path | None = None,
    verify_state_digest: bool = False,
    timeout_seconds: int = 43200,
) -> int:
    if steps <= 0 or timeout_seconds <= 0:
        raise failure(ErrorCode.INVALID_CONFIGURATION, "steps and timeout must be positive")
    configuration_started = time.perf_counter()
    requested = read_settings(config.resolve()) if config is not None else None
    loaded = None
    if resume is not None:
        loaded = load_checkpoint(resume.resolve())
        saved = loaded.manifest
        configuration, identity, job_id = saved["configuration"], saved["identity"], saved["jobId"]
        validate_resume_configuration(configuration, identity, requested)
        settings = configuration["settings"]
        if saved["tp"] != settings["tensorParallelSize"]:
            raise failure(ErrorCode.INCOMPATIBLE_STATE, "checkpoint TP differs from configuration")
        progress = saved["progress"]
        if (
            set(progress) != {"localStep", "exampleCursor", "version"}
            or any(type(v) is not int or v < 0 for v in progress.values())
            or progress["version"] != progress["localStep"] // settings["stepsPerSync"]
            or progress["exampleCursor"]
            != progress["localStep"]
            * settings["gradientAccumulationSteps"]
            * settings.get("microBatchSize", 1)
        ):
            raise failure(
                ErrorCode.INCOMPATIBLE_STATE, "checkpoint training progress is inconsistent"
            )
    else:
        if requested is None:
            raise failure(
                ErrorCode.INVALID_CONFIGURATION,
                "new training requires --config; resume requires --resume",
            )
        configuration = prepare_configuration(requested)
        identity, job_id = configuration_digest(configuration), uuid4().hex
        settings = configuration["settings"]
        progress = {"localStep": 0, "exampleCursor": 0, "version": 0}
    if settings.get("tensorboard", False) and importlib.util.find_spec("tensorboard") is None:
        raise failure(
            ErrorCode.CAPABILITY_UNSUPPORTED,
            "tensorboard requires the training-observability image",
        )
    startup_timings = {"configurationSeconds": time.perf_counter() - configuration_started}
    print(json.dumps({"event": "train-configuration-ready", **startup_timings}), flush=True)
    output = output.resolve()
    if output.exists():
        raise FileExistsError("training output already exists")
    manifest: dict[str, Any] = {
        "config": configuration["modelConfig"],
        "tensors": configuration["tensors"],
        "initialSource": configuration.get("initialSource"),
        "tp": settings["tensorParallelSize"],
        "transport": "pipeline",
        "parameterDtype": settings["parameterDtype"],
        "accumulatorDtype": "FLOAT32",
        "aggregationBuffer": "reuse",
        "normWorkers": 4,
        "output": str(output),
        "dataDirectory": settings["datasetDirectory"],
        "sequenceLength": settings["sequenceLength"],
        "accumulation": settings["gradientAccumulationSteps"],
        "microBatchSize": settings.get("microBatchSize", 1),
        "allowTF32": settings.get("allowTF32", False),
        "tensorboard": settings.get("tensorboard", False),
        "activationRecomputeLayers": settings.get("activationRecomputeLayers", 0),
        "learningRate": settings["learningRate"],
        "seed": settings["seed"],
        "stepsPerSync": settings["stepsPerSync"],
        "stepsToRun": steps,
        "resumeGeneration": str(loaded.directory) if loaded is not None else None,
        "checkpointStaging": None,
        "identity": identity,
        "jobId": job_id,
        "startingVersion": progress["version"],
        "expectedProgress": progress,
        "verifyStateDigest": verify_state_digest,
        "token": secrets.token_hex(32),
    }
    if loaded is not None:
        from di_ps.training.torch_run_checkpoint import validate_checkpoint_file

        for rank in range(manifest["tp"]):
            validate_checkpoint_file(
                loaded.directory / f"rank-{rank}.pt",
                identity=identity,
                job_id=job_id,
                rank=rank,
                tp=manifest["tp"],
                version=progress["version"],
                accumulation=manifest["accumulation"] * manifest["microBatchSize"],
                expected_progress=progress,
                require_cuda=True,
            )

    # Material preflight above writes nothing. Resource ownership starts here.
    from di_ps.training.tp_run_ps import ParameterServer
    from di_ps.training.tp_run_wire import send_json

    ps: ParameterServer | None = None
    server: _TrainingServer | None = None
    thread: threading.Thread | None = None
    process: subprocess.Popen[bytes] | None = None
    staging: Path | None = None
    checkpoint: Path | None = None
    private = output / ".session.json"
    output_created = False
    error: str | None = None
    caught: BaseException | None = None
    cleanup_errors: list[str] = []
    code = 1
    started = time.perf_counter()
    try:
        output.mkdir(parents=True, exist_ok=False)
        output_created = True
        if checkpoint_dir is not None:
            staging = begin_checkpoint(checkpoint_dir.resolve())
        manifest["checkpointStaging"] = str(staging) if staging is not None else None
        initialization_started = time.perf_counter()
        ps = ParameterServer(manifest)
        if loaded is not None:
            ps.load_state(loaded.directory / "ps.npy", progress["version"])
        else:
            ps.initialize_from_source()
        startup_timings["psInitializationSeconds"] = time.perf_counter() - initialization_started
        print(json.dumps({"event": "train-ps-ready", **startup_timings}), flush=True)
        active_ps = ps

        class Handler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                try:
                    with active_ps.request():
                        active_ps.handle(self.request)
                except Exception as exc:
                    print("PS request failed:", type(exc).__name__, str(exc), flush=True)
                    try:
                        send_json(self.request, {"error": type(exc).__name__})
                    except OSError:
                        pass

        server = _TrainingServer(("127.0.0.1", 0), Handler)
        manifest["port"] = server.server_address[1]
        with os.fdopen(
            os.open(private, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
        ) as stream:
            json.dump(manifest, stream, allow_nan=False)
        _json_file(output / "configuration.json", configuration)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        print(
            json.dumps(
                {
                    "event": "train-start",
                    "jobId": job_id,
                    "resume": loaded is not None,
                    "tp": manifest["tp"],
                    "stepsToRun": steps,
                    "startingVersion": ps.version,
                    "checkpointEnabled": staging is not None,
                }
            ),
            flush=True,
        )
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={manifest['tp']}",
                "--module",
                "di_ps.training.tp_run_worker",
            ],
            env=dict(
                os.environ,
                DI_PS_TRAIN_MANIFEST=str(private),
                OMP_NUM_THREADS="1",
                CUDA_DEVICE_MAX_CONNECTIONS="1",
            ),
            start_new_session=True,
        )
        code = process.wait(timeout=timeout_seconds)
        if code:
            raise failure(
                ErrorCode.PLATFORM_OPERATION_FAILED, "training Worker failed; see rank logs"
            )
        # ACK reception may precede the handler's finally. Join handlers before
        # observing or saving PS state, without sleeps or speculative retries.
        _stop_server(server, thread)
        server = None
        thread = None
        ranks = [read_json(output / f"rank-{rank}.json") for rank in range(manifest["tp"])]
        completed = {
            "localStep": progress["localStep"] + steps,
            "exampleCursor": progress["exampleCursor"]
            + steps * settings["gradientAccumulationSteps"] * settings.get("microBatchSize", 1),
            "version": (progress["localStep"] + steps) // settings["stepsPerSync"],
        }
        if ps.version != completed["version"] or any(
            row["localStep"] != completed["localStep"]
            or row["exampleCursor"] != completed["exampleCursor"]
            or row["completedVersion"] != completed["version"]
            for row in ranks
        ):
            raise failure(ErrorCode.INCOMPATIBLE_STATE, "PS and Worker completion progress differ")
        if staging is not None:
            ps.save_state(staging / "ps.npy")
            assert checkpoint_dir is not None
            checkpoint = publish_checkpoint(
                checkpoint_dir.resolve(),
                staging,
                configuration=configuration,
                identity=identity,
                job_id=job_id,
                progress=completed,
                tp=manifest["tp"],
            )
        code = 0
    except BaseException as exc:
        code = code or 1
        error = f"{type(exc).__name__}: {exc}"
        caught = exc
    finally:
        # Continue every cleanup even if an earlier cleanup itself fails.
        try:
            _terminate_worker(process)
        except Exception as exc:
            cleanup_errors.append(f"Worker cleanup: {type(exc).__name__}: {exc}")
        try:
            if server is not None:
                _stop_server(server, thread)
        except Exception as exc:
            cleanup_errors.append(f"PS server cleanup: {type(exc).__name__}: {exc}")
        try:
            if output_created:
                private.unlink(missing_ok=True)
        except Exception as exc:
            cleanup_errors.append(f"session cleanup: {type(exc).__name__}: {exc}")
        try:
            if ps is not None:
                ps.close(timeout=30)
        except Exception as exc:
            cleanup_errors.append(f"PS cleanup: {type(exc).__name__}: {exc}")
        try:
            # This path is allocated by this invocation, and is never a prior
            # published generation. Publication may already have renamed it.
            if checkpoint is None and staging is not None and staging.exists():
                shutil.rmtree(staging)
        except Exception as exc:
            cleanup_errors.append(f"checkpoint staging cleanup: {type(exc).__name__}: {exc}")
        if cleanup_errors:
            code = code or 1
            if error is None:
                error = "; ".join(cleanup_errors)
        if output_created:
            try:
                _json_file(
                    output / "result.json",
                    {
                        "status": "PASSED" if code == 0 else "FAILED",
                        "exitCode": code,
                        "error": error,
                        "cleanupErrors": cleanup_errors,
                        "profile": "same-host-single-worker-tp-single-ps",
                        "formalMetadataCommit": False,
                        "jobId": job_id,
                        "identity": identity,
                        "resumed": loaded is not None,
                        "startupTimings": startup_timings,
                        "sourceValidation": "checkpoint" if loaded is not None else "metadata",
                        "startingProgress": progress,
                        "completedVersion": ps.version if ps is not None else None,
                        "stepsRequested": steps,
                        "checkpoint": str(checkpoint) if checkpoint else None,
                        "parameterDtype": manifest["parameterDtype"],
                        "nativeDtype": "FLOAT32",
                        "elapsedSeconds": time.perf_counter() - started,
                        "psTransfers": ps.events if ps is not None else [],
                        "aggregations": ps.aggregations if ps is not None else [],
                    },
                )
            except Exception:
                if caught is None:
                    raise
    if caught is not None:
        raise caught
    if cleanup_errors:
        raise failure(ErrorCode.PLATFORM_OPERATION_FAILED, "training resource cleanup failed")
    return code
