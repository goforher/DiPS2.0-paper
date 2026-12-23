"""Bounded two-buffer CUDA/CPU/TCP staging for the same-host TP training profile."""

import math
import socket
import time
from collections import deque
from collections.abc import Iterable
from typing import Any

import torch
from numpy.typing import NDArray

from di_ps.training.tp_run_wire import BLOCK, flat_segments, recv_into_array, send_array


class CudaTransferPool:
    def __init__(self, parameter_dtype: str = "FLOAT32") -> None:
        if parameter_dtype not in ("FLOAT32", "BFLOAT16"):
            raise ValueError("unsupported parameter dtype")
        self.parameter_dtype = parameter_dtype
        self.width = 2 if parameter_dtype == "BFLOAT16" else 4
        self.buffers = [
            torch.empty(
                BLOCK // self.width,
                dtype=torch.bfloat16 if self.width == 2 else torch.float32,
                pin_memory=True,
            )
            for _ in range(2)
        ]
        self.stream = torch.cuda.Stream()  # type: ignore[no-untyped-call]
        self.events = [torch.cuda.Event() for _ in self.buffers]  # type: ignore[no-untyped-call]
        self.busy = [False, False]

    @staticmethod
    def _wire(value: torch.Tensor) -> NDArray[Any]:
        return value.view(torch.uint16).numpy() if value.dtype is torch.bfloat16 else value.numpy()

    def close(self) -> None:
        # DMA must finish before backing storage is released, including failures.
        self.stream.synchronize()
        self.busy = [False, False]

    def transfer(
        self, sock: socket.socket, tensors: Iterable[torch.Tensor], *, receive: bool
    ) -> dict[str, float]:
        metrics = {
            "copyEnqueueSeconds": 0.0,
            "copyWaitSeconds": 0.0,
            "socketAndHashSeconds": 0.0,
            "chunks": 0,
            "bytes": 0,
            "pinnedBufferBytes": 2 * BLOCK,
        }
        self.stream.wait_stream(torch.cuda.current_stream())
        pending: deque[tuple[int, int]] = deque()

        def send_pending() -> None:
            index, count = pending.popleft()
            started = time.perf_counter()
            self.events[index].synchronize()
            metrics["copyWaitSeconds"] += time.perf_counter() - started
            started = time.perf_counter()
            send_array(sock, self._wire(self.buffers[index][:count]))
            metrics["socketAndHashSeconds"] += time.perf_counter() - started
            self.busy[index] = False

        try:
            ordinal = 0
            for target in tensors:
                count = math.prod(target.shape)
                for offset in range(0, count, BLOCK // self.width):
                    size = min(BLOCK // self.width, count - offset)
                    index = ordinal % 2
                    if receive and self.busy[index]:
                        started = time.perf_counter()
                        self.events[index].synchronize()
                        metrics["copyWaitSeconds"] += time.perf_counter() - started
                        self.busy[index] = False
                    elif not receive and len(pending) == 2:
                        send_pending()
                    flat = self.buffers[index][:size]
                    if receive:
                        started = time.perf_counter()
                        recv_into_array(sock, self._wire(flat))
                        metrics["socketAndHashSeconds"] += time.perf_counter() - started
                    started = time.perf_counter()
                    with torch.cuda.stream(self.stream), torch.no_grad():
                        position = 0
                        for part in flat_segments(target, offset, size):
                            elements = part.numel()
                            host = flat[position : position + elements].view(part.shape)
                            if receive:
                                part.copy_(host, non_blocking=True)
                            else:
                                host.copy_(part, non_blocking=True)
                            position += elements
                        self.events[index].record(self.stream)  # type: ignore[no-untyped-call]
                    metrics["copyEnqueueSeconds"] += time.perf_counter() - started
                    self.busy[index] = True
                    if not receive:
                        pending.append((index, size))
                    ordinal += 1
                    metrics["chunks"] += 1
                    metrics["bytes"] += size * self.width
            while pending:
                send_pending()
        finally:
            started = time.perf_counter()
            self.close()
            metrics["copyWaitSeconds"] += time.perf_counter() - started
        return metrics
