"""Bounded TCP/SHA/ACK transport for the same-host TP training profile.

This profile uses a session capability and in-memory PS versions; it does not
implement the PostgreSQL metadata COMMIT protocol.
"""

import hashlib
import json
import math
import socket
import struct
import time
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

BLOCK = 4 << 20
MAX_TENSOR = 3 << 30


def exact(sock: socket.socket, count: int) -> bytearray:
    data = bytearray(count)
    view = memoryview(data)
    at = 0
    while at < count:
        got = sock.recv_into(view[at:])
        if not got:
            raise EOFError("training peer disconnected")
        at += got
    return data


def send_json(sock: socket.socket, value: dict[str, Any]) -> None:
    raw = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    if len(raw) > 1 << 20:
        raise ValueError("control frame too large")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def recv_json(sock: socket.socket) -> dict[str, Any]:
    count = struct.unpack("!I", exact(sock, 4))[0]
    if not 0 < count <= 1 << 20:
        raise ValueError("control frame outside limit")
    value = json.loads(exact(sock, count))
    if not isinstance(value, dict):
        raise ValueError("control frame must be object")
    if "error" in value:
        raise RuntimeError(value["error"])
    return value


def send_array(
    sock: socket.socket, value: NDArray[Any], *, timings: dict[str, float] | None = None
) -> None:
    array = np.ascontiguousarray(value)
    if array.dtype not in (np.dtype("<f4"), np.dtype("<u2")):
        raise ValueError("tensor wire dtype must be FP32 or BF16 bits")
    if not 0 < array.nbytes <= MAX_TENSOR:
        raise ValueError("tensor frame outside limit")
    raw = array.data.cast("B")
    started = time.perf_counter() if timings is not None else 0.0
    digest = hashlib.sha256(raw).hexdigest()
    if timings is not None:
        timings["hashSeconds"] = timings.get("hashSeconds", 0.0) + time.perf_counter() - started
        started = time.perf_counter()
    send_json(sock, {"bytes": len(raw), "sha256": digest})
    for at in range(0, len(raw), BLOCK):
        sock.sendall(raw[at : at + BLOCK])
    if timings is not None:
        timings["socketSendSeconds"] = (
            timings.get("socketSendSeconds", 0.0) + time.perf_counter() - started
        )


def recv_array(sock: socket.socket, shape: Sequence[int], dtype: str = "FLOAT32") -> NDArray[Any]:
    if dtype not in ("BFLOAT16", "FLOAT32"):
        raise ValueError("unsupported tensor wire dtype")
    width = 2 if dtype == "BFLOAT16" else 4
    count = math.prod(shape) * width
    if not 0 < count <= MAX_TENSOR:
        raise ValueError("tensor geometry outside limit")
    header = recv_json(sock)
    if header.keys() != {"bytes", "sha256"} or header["bytes"] != count:
        raise ValueError("tensor frame geometry mismatch")
    array = np.empty(shape, dtype="<u2" if width == 2 else "<f4")
    raw = array.data.cast("B")
    digest = hashlib.sha256()
    for at in range(0, count, BLOCK):
        part = raw[at : at + BLOCK]
        pos = 0
        while pos < len(part):
            got = sock.recv_into(part[pos:])
            if not got:
                raise EOFError("incomplete tensor")
            pos += got
        digest.update(part)
    if digest.hexdigest() != header["sha256"] or not finite_wire(array):
        raise ValueError("nonfinite or corrupt tensor")
    return from_wire(array)


def finite_wire(array: NDArray[Any]) -> bool:
    if array.dtype == np.dtype("<u2"):
        return bool(((array & 0x7F80) != 0x7F80).all())
    return bool(np.isfinite(array).all())


def from_wire(array: NDArray[Any]) -> NDArray[Any]:
    if array.dtype == np.dtype("<u2"):
        return (array.astype("<u4") << 16).view("<f4")
    return array


def to_bfloat16_bits(value: NDArray[Any], output: NDArray[Any]) -> None:
    """Round finite FP32 to BF16, ties to even, with an overflow check."""
    source = np.asarray(value, dtype="<f4")
    if source.shape != output.shape or output.dtype != np.dtype("<u2"):
        raise ValueError("BF16 conversion geometry differs")
    if not np.isfinite(source).all():
        raise ValueError("nonfinite source tensor")
    bits = source.view("<u4")
    rounded = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype("<u2")
    if not finite_wire(rounded):
        raise ValueError("BF16 conversion overflow")
    np.copyto(output, rounded)


def connect(manifest: dict[str, Any], rank: int, action: str, version: int) -> socket.socket:
    timeout = manifest.get("ioTimeoutSeconds", 1800)
    sock = socket.create_connection(
        (manifest.get("host", "127.0.0.1"), manifest["port"]), timeout=timeout
    )
    sock.settimeout(timeout)
    if manifest.get("transport") == "pipeline":
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    header = {"token": manifest["token"], "rank": rank, "action": action, "version": version}
    if "workerId" in manifest:
        header.update(workerId=manifest["workerId"], tokens=manifest.get("roundTokens", 0))
        if "runId" in manifest:
            header.update(runId=manifest["runId"], instanceId=manifest["instanceId"])
    send_json(sock, header)
    recv_json(sock)
    return sock


def geometry(
    name: str, shape: Sequence[int], rank: int, tp: int
) -> tuple[tuple[int, ...], tuple[slice, ...], bool]:
    from di_ps.models.qwen_layout import geometry as qwen_geometry

    return qwen_geometry(name, shape, rank, tp)


def flat_segments(value: Any, offset: int, count: int) -> Iterator[Any]:
    """Yield views covering a logical C-order interval, including strided shards.

    Never flatten the whole tensor: reshape of a noncontiguous TP view can copy
    the entire shard and silently lose writes on download.
    """
    if offset < 0 or count < 0 or offset + count > math.prod(value.shape):
        raise ValueError("flat interval outside tensor")
    if len(value.shape) == 1:
        if count:
            yield value[offset : offset + count]
        return
    stride = math.prod(value.shape[1:])
    while count:
        row, within = divmod(offset, stride)
        if within or count < stride:
            take = min(count, stride - within)
            yield from flat_segments(value[row], within, take)
        else:
            rows = count // stride
            take = rows * stride
            yield value[row : row + rows]
        offset += take
        count -= take


def copy_flat_chunk(value: NDArray[Any], offset: int, flat: NDArray[Any], *, install: bool) -> None:
    """CPU reference copy; each temporary is at most one transport chunk."""
    position = 0
    for part in flat_segments(value, offset, flat.size):
        count = part.size
        if install:
            part[...] = flat[position : position + count].reshape(part.shape)
        else:
            flat[position : position + count] = np.asarray(part).reshape(-1)
        position += count


def recv_into_array(sock: socket.socket, array: NDArray[Any]) -> None:
    """Validate a single bounded chunk into caller-owned reusable storage."""
    if not array.flags.c_contiguous or array.dtype not in (np.dtype("<f4"), np.dtype("<u2")):
        raise ValueError("receive buffer must be contiguous FP32 or BF16 bits")
    raw = array.data.cast("B")
    if not 0 < len(raw) <= BLOCK:
        raise ValueError("chunk outside receive budget")
    header = recv_json(sock)
    if header.keys() != {"bytes", "sha256"} or header["bytes"] != len(raw):
        raise ValueError("chunk geometry mismatch")
    pos = 0
    while pos < len(raw):
        got = sock.recv_into(raw[pos:])
        if not got:
            raise EOFError("incomplete chunk")
        pos += got
    if hashlib.sha256(raw).hexdigest() != header["sha256"] or not finite_wire(array):
        raise ValueError("nonfinite or corrupt chunk")


def stream_cpu_array(
    sock: socket.socket,
    value: NDArray[Any],
    buffer: NDArray[Any],
    *,
    receive: bool,
    timings: dict[str, float] | None = None,
) -> None:
    from di_ps.training.native_ps_norm import pack_bfloat16

    staging = None
    count = math.prod(value.shape)
    for offset in range(0, count, buffer.size):
        chunk = buffer[: min(buffer.size, count - offset)]
        started = time.perf_counter() if timings is not None else 0.0
        if receive:
            recv_into_array(sock, chunk)
            if timings is not None:
                timings["socketReceiveAndVerifySeconds"] = (
                    timings.get("socketReceiveAndVerifySeconds", 0.0)
                    + time.perf_counter()
                    - started
                )
                started = time.perf_counter()
            copy_flat_chunk(value, offset, from_wire(chunk), install=True)
            if timings is not None:
                timings["installSeconds"] = (
                    timings.get("installSeconds", 0.0) + time.perf_counter() - started
                )
        else:
            if chunk.dtype == np.dtype("<u2"):
                position = 0
                for part in flat_segments(value, offset, chunk.size):
                    target = chunk[position : position + part.size]
                    if pack_bfloat16(part, target):
                        if timings is not None:
                            timings["nativePackParts"] = timings.get("nativePackParts", 0.0) + 1
                    else:
                        if staging is None:
                            staging = np.empty(buffer.size, dtype="<f4")
                        source = staging[: part.size]
                        copy_flat_chunk(part, 0, source, install=False)
                        to_bfloat16_bits(source, target)
                    position += part.size
            else:
                copy_flat_chunk(value, offset, chunk, install=False)
            if timings is not None:
                timings["packSeconds"] = (
                    timings.get("packSeconds", 0.0) + time.perf_counter() - started
                )
            send_array(sock, chunk, timings=timings)
        if timings is not None:
            timings["bytes"] = timings.get("bytes", 0.0) + chunk.nbytes
            timings["chunks"] = timings.get("chunks", 0.0) + 1
