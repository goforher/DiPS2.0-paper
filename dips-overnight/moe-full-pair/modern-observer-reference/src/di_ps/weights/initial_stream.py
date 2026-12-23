"""Local PS initial parameter stream shared by HF and native checkpoint readers.

Chunks contain canonical tensor name, flat element offset and contiguous wire
values (BF16 uint16 bits or FP32). Framework-specific readers own layout changes.
This is the local training profile adapter, not the formal IWeightSource service.
"""

import math
from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


def initial_chunks(
    manifest: dict[str, Any], block_bytes: int
) -> Generator[tuple[str, int, NDArray[Any]], None, None]:
    if type(block_bytes) is not int or block_bytes < 4:
        raise ValueError("initial stream block must hold at least one FP32 element")
    source = manifest.get("initialSource")
    if source is not None:
        if source.get("kind") != "legacy-torch-v1":
            raise ValueError("unsupported initial weight source")
        from di_ps.weights.initial_torch import direct_chunks

        yield from direct_chunks(source, manifest["tensors"], block_bytes)
        return
    for name, spec in manifest["tensors"].items():
        shape = tuple(spec["shape"])
        if not shape or any(type(size) is not int or size <= 0 for size in shape):
            raise ValueError("invalid source tensor shape")
        count = math.prod(shape)
        stored = spec.get("dtype", "FLOAT32")
        if stored not in ("FLOAT32", "BFLOAT16"):
            raise ValueError("unsupported source tensor dtype")
        offset = spec["offset"]
        if type(offset) is not int or offset < 0:
            raise ValueError("invalid source tensor offset")
        width = 2 if stored == "BFLOAT16" else 4
        path = Path(spec["file"])
        if path.stat().st_size < offset + count * width:
            raise ValueError("truncated source tensor")
        values = np.memmap(
            path, mode="r", dtype="<u2" if width == 2 else "<f4", offset=offset, shape=(count,)
        )
        for start in range(0, count, block_bytes // width):
            yield name, start, values[start : start + block_bytes // width]
