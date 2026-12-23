"""Single CPU PS for the same-host TP training command.

This profile is a bounded single-Worker training runtime, with TCP/SHA/ACK and
explicit checkpoint files. It does not implement formal metadata COMMIT or
distributed job recovery. The in-memory numerical path matches the TP benchmark.
"""

import hmac
import math
import os
import socket
import threading
import time
from array import array
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from di_ps.contracts.training import DType
from di_ps.training.numpy_shard_numerics import NumpyAggregationWorkspace, NumpyShardNumerics
from di_ps.training.tp_run_wire import (
    BLOCK,
    finite_wire,
    from_wire,
    geometry,
    recv_array,
    recv_json,
    send_array,
    send_json,
    stream_cpu_array,
    to_bfloat16_bits,
)


class ParameterServer:
    def __init__(self, manifest: dict[str, Any]) -> None:
        self.manifest = manifest
        self.offsets: dict[str, int] = {}
        count = 0
        for name, spec in manifest["tensors"].items():
            self.offsets[name] = count
            count += math.prod(spec["shape"])
        self.current = np.empty(count, dtype="<f4")
        self.uploaded = np.empty_like(self.current)
        self.version = -1
        self.lock = threading.Lock()
        self.received: dict[tuple[str, int], set[int]] = {}
        self.active: set[tuple[str, int, int]] = set()
        self.events: list[dict[str, Any]] = []
        self.aggregations: list[dict[str, Any]] = []
        self.started = time.perf_counter()
        self.aggregation_buffer = manifest.get("aggregationBuffer", "reuse")
        self.accumulator_dtype = DType(manifest.get("accumulatorDtype", "FLOAT64"))
        self.parameter_dtype = manifest.get("parameterDtype", "FLOAT32")
        if self.parameter_dtype not in ("FLOAT32", "BFLOAT16"):
            raise ValueError("unsupported parameter dtype")
        self.parameter_width = 2 if self.parameter_dtype == "BFLOAT16" else 4
        self.norm_workers = manifest.get("normWorkers", 4)
        if type(self.norm_workers) is not int or not 1 <= self.norm_workers <= 16:
            raise ValueError("invalid norm worker count")
        if self.aggregation_buffer not in {"allocate", "reuse"}:
            raise ValueError("invalid aggregation buffer mode")
        available = (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else (os.cpu_count() or 1)
        )
        default_load_workers = min(16, available)
        if "sourceLoadWorkers" not in manifest and "DI_PS_SOURCE_LOAD_WORKERS" in os.environ:
            default_load_workers = int(os.environ["DI_PS_SOURCE_LOAD_WORKERS"])
        self.source_load_workers = manifest.get("sourceLoadWorkers", default_load_workers)
        if type(self.source_load_workers) is not int or not 1 <= self.source_load_workers <= 16:
            raise ValueError("source load worker count must be between 1 and 16")
        self.workspace: NumpyAggregationWorkspace | None = None
        self._requests = threading.Condition()
        self._request_count = 0
        self._closing = False

    @contextmanager
    def _quiescent(self) -> Iterator[None]:
        """Hold admission closed while a coordinator handles durable state."""
        with self._requests, self.lock:
            if self._closing or self._request_count or self.active:
                raise RuntimeError("PS state operation requires no in-flight requests")
            yield

    @staticmethod
    def _validate_finite(value: NDArray[Any]) -> None:
        # Keep temporary boolean buffers bounded for full-size Qwen weights.
        flat = value.reshape(-1)
        for start in range(0, flat.size, BLOCK // 4):
            if not finite_wire(flat[start : start + BLOCK // 4]):
                raise ValueError("PS weights contain nonfinite values")

    def save_state(self, path: Path) -> dict[str, Any]:
        """Save a complete FP32 PS image; the caller publishes its generation."""
        with self._quiescent():
            if self.version < 0:
                raise ValueError("cannot checkpoint an uninitialized PS")
            self._validate_finite(self.current)
            with path.open("xb") as stream:
                np.save(stream, self.current, allow_pickle=False)
                stream.flush()
                os.fsync(stream.fileno())
            return {"version": self.version, "shape": list(self.current.shape), "dtype": "float32"}

    def load_state(self, path: Path, version: int) -> None:
        """Validate every value before installing a saved version; no Genesis."""
        if type(version) is not int or version < 0:
            raise ValueError("invalid PS checkpoint version")
        with self._quiescent():
            value = np.load(path, mmap_mode="r", allow_pickle=False)
            if not isinstance(value, np.ndarray):
                value.close()
                raise ValueError("PS checkpoint must be one NPY array")
            try:
                if value.shape != self.current.shape or value.dtype != np.dtype("<f4"):
                    raise ValueError("PS checkpoint geometry or dtype differs")
                self._validate_finite(value)
                np.copyto(self.current, value, casting="no")
            finally:
                del value
            self.version = version
            self.received.clear()
            self.active.clear()

    def initialize_from_source(self) -> None:
        """Read each source once and expand directly into the final FP32 storage."""
        from di_ps.training.native_ps_norm import load_source

        with self._quiescent():
            if self.version != -1:
                raise ValueError("PS is already initialized; refusing to overwrite it")
            from di_ps.weights.initial_stream import initial_chunks

            stream = initial_chunks(self.manifest, 64 << 20)
            try:
                for name, offset, values in stream:
                    if getattr(self, "stop_event", None) is not None and self.stop_event.is_set():
                        raise RuntimeError("PS initialization cancelled")
                    begin = self.offsets[name] + offset
                    destination = self.current[begin : begin + values.size]
                    if not load_source(values, destination, self.source_load_workers):
                        for start in range(0, values.size, BLOCK // values.itemsize):
                            piece = values[start : start + BLOCK // values.itemsize]
                            if not finite_wire(piece):
                                raise ValueError("source tensor contains nonfinite values")
                            destination[start : start + piece.size] = from_wire(piece)
            finally:
                stream.close()
            self.version = 0
            self.received.clear()
            self.active.clear()

    @contextmanager
    def request(self) -> Iterator[None]:
        """Keep native work alive until its handler exits, including on failure."""
        with self._requests:
            if self._closing:
                raise RuntimeError("training PS is closing")
            self._request_count += 1
        try:
            yield
        finally:
            with self._requests:
                self._request_count -= 1
                self._requests.notify_all()

    def close(self, timeout: float = 5.0) -> None:
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("invalid PS close timeout")
        deadline = time.monotonic() + timeout
        with self._requests:
            self._closing = True
            while self._request_count:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"training PS still has {self._request_count} active request(s)"
                    )
                self._requests.wait(remaining)
            if self.workspace is not None:
                self.workspace.close()
                self.workspace = None

    def view(self, storage: NDArray[Any], name: str, rank: int) -> NDArray[Any]:
        spec = self.manifest["tensors"][name]
        shape, select, _ = geometry(name, spec["shape"], rank, self.manifest["tp"])
        offset = self.offsets[name]
        full = storage[offset : offset + math.prod(spec["shape"])].reshape(spec["shape"])
        result = full[select]
        assert result.shape == shape
        return result

    def handle(self, sock: socket.socket) -> None:
        sock.settimeout(1800)
        if self.manifest.get("transport") == "pipeline":
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        request = recv_json(sock)
        if set(request) != {"token", "rank", "action", "version"} or not hmac.compare_digest(
            request["token"], self.manifest["token"]
        ):
            raise ValueError("invalid training session")
        rank, action, version = request["rank"], request["action"], request["version"]
        if type(rank) is not int or not 0 <= rank < self.manifest["tp"]:
            raise ValueError("invalid rank")
        if type(version) is not int:
            raise ValueError("invalid version")
        allowed = {"initial", "initialize", "upload", "aggregate", "download"}
        if action not in allowed:
            raise ValueError("invalid action")
        required = -1 if action in ("initial", "initialize") else version
        if action == "download":
            required = version
        with self.lock:
            if self.version != required:
                raise ValueError("stale training version")
        send_json(sock, {"accepted": True})
        start, byte_count = time.perf_counter(), 0
        if action in ("initialize", "aggregate"):
            if rank != 0:
                raise ValueError("only Worker coordinator publishes")
            previous = "initial" if action == "initialize" else "upload"
            with self.lock:
                if self.received.get((previous, version), set()) != set(range(self.manifest["tp"])):
                    raise ValueError("incomplete Worker contribution")
            if action == "aggregate":
                result = self.aggregate(version)
            else:
                self.version = 0
                result = {"version": 0}
            send_json(sock, result)
        else:
            key = (action, version, rank)
            with self.lock:
                if key in self.active or rank in self.received.get((action, version), set()):
                    raise ValueError("duplicate rank transfer")
                self.active.add(key)
            storage = self.current if action in ("initial", "download") else self.uploaded
            pipeline = self.manifest.get("transport") == "pipeline"
            buffer = (
                np.empty(
                    BLOCK // self.parameter_width,
                    dtype="<u2" if self.parameter_width == 2 else "<f4",
                )
                if pipeline
                else None
            )
            for name, spec in self.manifest["tensors"].items():
                shape, _, replicated = geometry(name, spec["shape"], rank, self.manifest["tp"])
                if action != "download" and replicated and rank != 0:
                    continue
                view = self.view(storage, name, rank)
                if pipeline:
                    assert buffer is not None
                    stream_cpu_array(sock, view, buffer, receive=action != "download")
                elif action == "download":
                    if self.parameter_width == 2:
                        bits = np.empty(shape, dtype="<u2")
                        to_bfloat16_bits(view, bits)
                        send_array(sock, bits)
                    else:
                        send_array(sock, view)
                else:
                    view[...] = recv_array(sock, shape, self.parameter_dtype)
                byte_count += math.prod(shape) * self.parameter_width
            with self.lock:
                self.received.setdefault((action, version), set()).add(rank)
                self.active.remove(key)
            send_json(sock, {"version": self.version, "bytes": byte_count})
        with self.lock:
            self.events.append(
                {
                    "action": action,
                    "rank": rank,
                    "version": version,
                    "bytes": byte_count,
                    "startSeconds": start - self.started,
                    "endSeconds": time.perf_counter() - self.started,
                }
            )

    def aggregate(self, version: int) -> dict[str, Any]:
        result = self.aggregate_uploads((self.uploaded,), (1.0,))
        self.version = version + 1
        result.update(version=self.version, workerContributions=1, tpRanks=self.manifest["tp"])
        self.aggregations.append(result)
        return result

    def _apply_numpy(self, gradient_view: NDArray[Any]) -> None:
        scratch = np.empty(
            min(len(self.current), 1 << 20),
            dtype=np.float32 if self.accumulator_dtype is DType.FLOAT32 else np.float64,
        )
        for at in range(0, len(self.current), 1 << 20):
            end = min(len(self.current), at + (1 << 20))
            value = scratch[: end - at]
            np.subtract(self.current[at:end], gradient_view[at:end], out=value)
            updated = value.astype(np.float32)
            if not np.isfinite(updated).all():
                raise ValueError("nonfinite PS update")
            if self.parameter_width == 2:
                bits = np.empty(updated.shape, dtype="<u2")
                to_bfloat16_bits(updated, bits)
                self.current[at:end] = from_wire(bits)
            else:
                self.current[at:end] = updated

    def aggregate_uploads(
        self, uploads: Sequence[NDArray[Any]], weights: Sequence[float]
    ) -> dict[str, Any]:
        """Explicit lease lifetime: finish writing current before releasing scratch."""
        started, cpu = time.perf_counter(), time.process_time()
        initialized = time.perf_counter()
        if self.aggregation_buffer == "reuse" and self.workspace is None:
            from di_ps.training.numpy_shard_numerics import NumpyAggregationWorkspace

            self.workspace = NumpyAggregationWorkspace(
                capacity=len(self.current),
                maxContributions=len(uploads),
                accumulatorDtype=self.accumulator_dtype,
                normWorkers=self.norm_workers,
            )
        initialization_seconds = time.perf_counter() - initialized
        phases: dict[str, float] = {}
        engine = NumpyShardNumerics(timings=phases, accumulatorDtype=self.accumulator_dtype)
        inputs = (self.current.data, tuple(x.data for x in uploads), tuple(weights))
        aggregate_started = time.perf_counter()
        lease = None
        gradient = None
        reader: AbstractContextManager[NDArray[Any]]
        if self.workspace is None:
            gradient, squared, legacy = engine.aggregate(*inputs)
            if not isinstance(gradient, array):
                raise TypeError("NumPy aggregation must return an owned native array")
            reader = nullcontext(
                np.frombuffer(
                    gradient,
                    dtype=np.float32 if self.accumulator_dtype is DType.FLOAT32 else np.float64,
                )
            )
        else:
            lease = engine.aggregateInto(*inputs, workspace=self.workspace)
            squared, legacy = lease.squaredNorm, lease.weightedCandidateSquaredNorm
            reader = lease.borrow()
        aggregate_seconds = time.perf_counter() - aggregate_started
        apply_started = time.perf_counter()
        try:
            with reader as gradient_view:
                from di_ps.training.native_ps_norm import apply_bfloat16

                if (
                    self.parameter_width == 2
                    and self.accumulator_dtype is DType.FLOAT32
                    and apply_bfloat16(self.current, gradient_view, self.norm_workers)
                ):
                    pass
                else:
                    self._apply_numpy(gradient_view)
        finally:
            # Include owned-array teardown in apply timing, as in the old PS.
            del reader, gradient
            if lease is not None:
                lease.release()
        return {
            "aggregationBuffer": self.aggregation_buffer,
            "accumulatorDtype": self.accumulator_dtype.value,
            "workspaceInitializationSeconds": initialization_seconds,
            "workspaceBytes": 0 if self.workspace is None else self.workspace.bufferBytes,
            "aggregateSeconds": aggregate_seconds,
            "aggregatePhases": phases,
            "applySeconds": time.perf_counter() - apply_started,
            "totalSeconds": time.perf_counter() - started,
            "cpuSeconds": time.process_time() - cpu,
            "squaredNorm": squared,
            "weightedCandidateSquaredNorm": legacy,
        }
