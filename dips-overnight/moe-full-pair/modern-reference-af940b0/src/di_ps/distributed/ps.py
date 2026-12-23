"""Independent CPU PS: authenticated TCP streams and fixed-member token-weighted rounds."""

import hmac
import math
import socket
import socketserver
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from di_ps.distributed.common import atomic_json, digest, endpoint, local_path, read_json
from di_ps.distributed.node import NodeSession
from di_ps.models.runtime import parameter_layout
from di_ps.training.parallel_layout import (
    owns_parameter,
    parameter_tensor_coordinates,
    transfer_ranks,
)
from di_ps.training.tp_run_ps import ParameterServer
from di_ps.training.tp_run_wire import BLOCK, recv_json, send_json, stream_cpu_array
from di_ps.training.train_command import _stop_server, _TrainingServer


class DistributedPS(ParameterServer):
    def __init__(
        self,
        manifest: dict[str, Any],
        workers: list[dict[str, Any]],
        stop: threading.Event,
        *,
        memory_budget: int,
        io_timeout: int = 120,
    ) -> None:
        count = sum(math.prod(s["shape"]) for s in manifest["tensors"].values())
        # Current + each Worker's full upload + one reusable aggregation workspace.
        if (len(workers) + 2) * count * 4 > memory_budget:
            raise ValueError("PS parameter buffers exceed memoryBudgetBytes before allocation")
        self.layout = parameter_layout(manifest.get("config", {}))
        super().__init__(manifest)
        self.workers = {w["id"]: w for w in workers}
        self.uploads = {
            w["id"]: (self.uploaded if i == 0 else np.empty_like(self.current))
            for i, w in enumerate(workers)
        }
        self.stop_event, self.io_timeout = stop, io_timeout
        self.condition = threading.Condition(threading.RLock())
        self.transfers: set[tuple[str, int, str, int]] = set()
        self.receipts: dict[str, set[int]] = {name: set() for name in self.workers}
        self.downloads: dict[str, set[int]] = {name: set() for name in self.workers}
        self.commits: dict[str, int] = {}
        self.last_result: dict[str, Any] | None = None
        self.failure: str | None = None

    def abort(self, reason: str) -> None:
        with self.condition:
            self.failure = reason
            self.stop_event.set()
            self.condition.notify_all()

    def _view(self, storage: Any, name: str, rank: int, tp: int) -> Any:
        shape = self.manifest["tensors"][name]["shape"]
        _, selection, _ = self.layout.geometry(name, shape, rank, tp)
        offset = self.offsets[name]
        return storage[offset : offset + math.prod(shape)].reshape(shape)[selection]

    def handle(self, sock: socket.socket) -> None:
        sock.settimeout(self.io_timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        req = recv_json(sock)
        required = {"token", "workerId", "rank", "action", "version", "tokens"}
        if "runId" in self.manifest:
            required |= {"runId", "instanceId"}
        if set(req) != required or req["workerId"] not in self.workers:
            raise ValueError("invalid distributed stream header")
        worker = self.workers[req["workerId"]]
        if "runId" in self.manifest and (
            req["runId"] != self.manifest["runId"] or req["instanceId"] != worker["instanceId"]
        ):
            raise ValueError("stream belongs to another run or Worker instance")
        if not isinstance(req["token"], str) or not hmac.compare_digest(
            req["token"], worker["token"]
        ):
            raise ValueError("invalid Worker data capability")
        name, rank, action, version = req["workerId"], req["rank"], req["action"], req["version"]
        if type(rank) is not int or rank not in transfer_ranks(worker):
            raise ValueError("invalid Worker rank")
        if (
            type(version) is not int
            or version < 0
            or action not in ("download", "upload", "aggregate")
        ):
            raise ValueError("invalid stream operation")
        try:
            with self.condition:
                if self.stop_event.is_set():
                    raise RuntimeError("job stopping")
                replay = (
                    action == "aggregate"
                    and version == self.version - 1
                    and self.last_result is not None
                )
                if version != self.version and not replay:
                    raise ValueError("stale global version")
                if action == "aggregate":
                    if rank != 0:
                        raise ValueError("only Worker rank zero seals a contribution")
                    send_json(sock, {"accepted": True})
                    result = self.commit(name, version, req["tokens"])
                    send_json(sock, result)
                    return
                key = (action, version, name, rank)
                if key in self.transfers:
                    raise ValueError("rank transfer already active")
                if action == "upload" and rank in self.receipts[name]:
                    raise ValueError("rank upload already acknowledged")
                if action == "upload" and self.downloads[name] != transfer_ranks(worker):
                    raise ValueError("Worker must finish installing this version before upload")
                self.transfers.add(key)
            start, byte_count = time.perf_counter(), 0
            phases: dict[str, float] = {}
            try:
                send_json(sock, {"accepted": True})
                storage = self.current if action == "download" else self.uploads[name]
                buffer = np.empty(
                    BLOCK // self.parameter_width,
                    dtype="<u2" if self.parameter_width == 2 else "<f4",
                )
                for tensor, spec in self.manifest["tensors"].items():
                    if not owns_parameter(
                        tensor, rank, worker, self.manifest.get("config", {}), transfer=True
                    ):
                        continue
                    if self.stop_event.is_set():
                        raise RuntimeError("job stopping")
                    tp_rank, tp = parameter_tensor_coordinates(tensor, rank, worker)
                    shape, _, replicated = self.layout.geometry(tensor, spec["shape"], tp_rank, tp)
                    if action == "upload" and replicated and tp_rank != 0:
                        continue
                    view = self._view(storage, tensor, tp_rank, tp)
                    stream_cpu_array(sock, view, buffer, receive=action == "upload", timings=phases)
                    byte_count += math.prod(shape) * self.parameter_width
                with self.condition:
                    (self.receipts if action == "upload" else self.downloads)[name].add(rank)
                send_json(sock, {"version": version, "bytes": byte_count})
            finally:
                with self.condition:
                    self.transfers.discard(key)
                    self.condition.notify_all()
            with self.condition:
                self.events.append(
                    dict(
                        workerId=name,
                        rank=rank,
                        action=action,
                        version=version,
                        bytes=byte_count,
                        seconds=time.perf_counter() - start,
                        phases=phases,
                    )
                )
        except Exception as exc:
            # A partial authenticated contribution is never published or silently retried.
            if not self.stop_event.is_set():
                self.abort(type(exc).__name__ + ": " + str(exc))
            raise

    def commit(self, worker_id: str, version: int, tokens: int) -> dict[str, Any]:
        # Caller holds condition. It is released by wait so independent Workers/ranks progress.
        if version == self.version - 1 and self.last_result is not None:
            if self.last_result["contributionTokens"].get(worker_id) != tokens:
                raise ValueError("replayed contribution differs")
            return self.last_result
        worker = self.workers[worker_id]
        budget = (
            self.manifest["stepsPerSync"]
            * worker["microBatchSize"]
            * worker["gradientAccumulationSteps"]
            * worker["sequenceLength"]
            * worker.get("dataParallelSize", 1)
        )
        if type(tokens) is not int or not 0 < tokens <= budget:
            raise ValueError("invalid supervised token count")
        if self.receipts[worker_id] != transfer_ranks(worker):
            raise ValueError("incomplete Worker contribution")
        if worker_id in self.commits and self.commits[worker_id] != tokens:
            raise ValueError("contribution token count changed")
        self.commits[worker_id] = tokens
        deadline = time.monotonic() + self.io_timeout
        while self.version == version:
            if self.stop_event.is_set():
                raise RuntimeError("round cancelled")
            if len(self.commits) == len(self.workers) and not self.transfers:
                names = list(self.workers)
                total = sum(self.commits.values())
                weights = [self.commits[name] / total for name in names]
                result = self.aggregate_uploads([self.uploads[name] for name in names], weights)
                self.version += 1
                result.update(
                    version=self.version,
                    workerContributions=len(names),
                    contributionTokens=dict(self.commits),
                    normalizedWeights=dict(zip(names, weights, strict=False)),
                )
                self.last_result = result
                self.aggregations.append(result)
                self.receipts = {name: set() for name in names}
                self.downloads = {name: set() for name in names}
                self.commits.clear()
                self.condition.notify_all()
                return result
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("incomplete global round timed out")
            self.condition.wait(min(0.2, remaining))
        assert self.last_result is not None
        return self.last_result


def initial_manifest(path: Path, config: dict[str, Any]) -> dict[str, Any]:
    model_dir = local_path(path, config["modelDirectory"])
    model = read_json(model_dir / "config.json")
    if "initialCheckpoint" in config:
        from di_ps.weights.initial_torch import prepare_direct_source

        source = config["initialCheckpoint"]
        descriptor, tensors, _ = prepare_direct_source(
            [str(local_path(path, p)) for p in source["paths"]],
            model_dir,
            source["layout"],
            source.get("maxBytes", 256 << 30),
        )
    else:
        from di_ps.weights.local_hf import open_runtime_weights

        local = open_runtime_weights(model_dir, verifyPayload=False)
        tensors = {
            name: {
                "shape": list(item.storedShape),
                "file": str(local.resolver.path(file)),
                "offset": item.byteOffset,
                "dtype": item.storedDtype.value,
            }
            for file in local.resolved.files
            for name, item in file.tensorIndex.items()
        }
        descriptor = None
    manifest = dict(
        config=model,
        tensors=dict(sorted(tensors.items())),
        initialSource=descriptor,
        tp=1,
        transport="pipeline",
        accumulatorDtype="FLOAT32",
        aggregationBuffer="reuse",
        normWorkers=config.get("normWorkers", 4),
    )
    if "sourceLoadWorkers" in config:
        manifest["sourceLoadWorkers"] = config["sourceLoadWorkers"]
    return manifest


def run(path: Path, *, run_id: str | None = None) -> int:
    config = read_json(path)
    if run_id:
        config["_runId"] = run_id
    output = local_path(path, config["output"])
    output.mkdir(parents=True, exist_ok=False)
    session = NodeSession(path, config, {"role": "ps"})
    ps, server, thread = None, None, None
    code = 1
    initialization: dict[str, float] = {}
    try:
        session.start()
        if session.stop.is_set():
            return 0

        class Handler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                try:
                    with ps.request():
                        ps.handle(self.request)
                except Exception as exc:
                    try:
                        send_json(self.request, {"error": str(exc)[:512]})
                    except OSError:
                        pass

        server = _TrainingServer(endpoint(config["listen"]), Handler)
        session.phase = "LOADING"
        started = time.perf_counter()
        resume = session.response.get("resumeCheckpoint")
        if resume:
            from di_ps.distributed.checkpoint_files import verify_files

            verify_files(resume["root"], resume["files"])
            manifest = dict(
                config=resume["model"]["config"],
                tensors=dict(sorted(resume["model"]["tensors"].items())),
                tp=1,
                transport="pipeline",
                accumulatorDtype="FLOAT32",
                aggregationBuffer="reuse",
                normWorkers=config.get("normWorkers", 4),
            )
        else:
            manifest = initial_manifest(path, config)
        initialization["metadataOrRestoreVerificationSeconds"] = time.perf_counter() - started
        plan = session.response["psPlan"]
        manifest.update(
            parameterDtype=plan["parameterDtype"],
            stepsPerSync=plan["stepsPerSync"],
            runId=session.response["runId"],
        )
        started = time.perf_counter()
        ps = DistributedPS(
            manifest,
            plan["workers"],
            session.stop,
            memory_budget=config["memoryBudgetBytes"],
            io_timeout=config.get("ioTimeoutSeconds", 1800),
        )
        initialization["allocationSeconds"] = time.perf_counter() - started
        started = time.perf_counter()
        if resume:
            ps.load_state(Path(resume["root"]) / "ps.npy", resume["version"])
        else:
            ps.initialize_from_source()
        initialization["restoreSeconds" if resume else "sourceInstallSeconds"] = (
            time.perf_counter() - started
        )
        # Model I/O overlaps member registration; freeze process-bound capabilities
        # only before opening the data handlers, never wait before loading weights.
        session.phase = "WAITING_MEMBERS"
        while not session.stop.is_set() and not session.response.get("membersReady"):
            session.stop.wait(0.1)
        if session.stop.is_set():
            return 0
        ps.workers = {w["id"]: w for w in session.response["psPlan"]["workers"]}
        if resume:
            # Every resumed rank installs its database-selected local checkpoint;
            # it need not download the same base a second time.
            ps.downloads = {name: transfer_ranks(w) for name, w in ps.workers.items()}
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        public = {
            "config": manifest["config"],
            "tensors": {
                n: {"shape": s["shape"], "dtype": s["dtype"]}
                for n, s in manifest["tensors"].items()
            },
        }
        session.request(
            "ready",
            {"model": {**public, "identity": digest(public), "endpoint": config["advertise"]}},
        )
        session.phase = "SERVING"
        checkpoint_step = None
        while not session.stop.wait(0.2):
            session.metrics = {"version": ps.version}
            requested = session.response.get("checkpointRequest")
            if requested is not None and requested != checkpoint_step:
                from di_ps.distributed.checkpoint_files import save_array

                with ps.condition:
                    if ps.version != requested // manifest["stepsPerSync"]:
                        continue
                    directory = output / "checkpoints" / str(requested)
                    entry = save_array(directory / "ps.npy", ps.current)
                receipt = dict(
                    step=requested,
                    version=ps.version,
                    root=str(directory),
                    files=[entry],
                    model={**public, "identity": digest(public)},
                )
                session.request("checkpoint", {"receipt": receipt})
                checkpoint_step = requested
        session.metrics = {"version": ps.version}
        if ps.failure and not session.coordinated_stop():
            session.failure = ps.failure
        code = 0 if not session.failure else 1
    except Exception as exc:
        if session.coordinated_stop():
            code = 0
        else:
            session.failure = type(exc).__name__ + ": " + str(exc)
            print("PS error:", type(exc).__name__, str(exc), flush=True)
    finally:
        session.phase = "CLEANUP"
        if ps is not None:
            session.stop.set()
            with ps.condition:
                ps.condition.notify_all()
        if server is not None:
            _stop_server(server, thread)
        if ps is not None:
            atomic_json(
                output / "result.json",
                {
                    "version": ps.version,
                    "failure": session.failure,
                    "aggregations": ps.aggregations,
                    "transfers": ps.events,
                    "initialization": initialization,
                    "formalMetadataCommit": bool(session.response.get("durableCheckpoint")),
                    "durableStep": session.response.get("durableStep"),
                },
            )
            ps.close()
            ps.uploads.clear()
        session.close()
    return code
