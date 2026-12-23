"""Optional compiled FP32 norm groups; NumPy remains the portable fallback."""

import ctypes
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


@lru_cache(maxsize=1)
def _library() -> tuple[Any, Any, Any, Any, Any, Any] | None:
    location = os.environ.get("DI_PS_NORM_LIBRARY")
    path = Path(location) if location else Path(__file__).with_name("libps_norm.so")
    if not path.is_file():
        return None
    library = ctypes.CDLL(str(path))
    operation = library.di_ps_norm_groups_f32
    operation.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int)
    operation.restype = ctypes.c_int
    apply = library.di_ps_apply_bf16_f32
    apply.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    apply.restype = ctypes.c_int
    aggregate = library.di_ps_aggregate_groups_f32
    aggregate.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
    )
    aggregate.restype = ctypes.c_int
    difference = library.di_ps_difference_groups_f32
    difference.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_int,
    )
    difference.restype = ctypes.c_int
    # Older installed libraries remain usable for aggregation; source loading
    # falls back to the bounded NumPy implementation when this symbol is absent.
    load = getattr(library, "di_ps_load_source_f32", None)
    if load is not None:
        load.argtypes = (
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
        )
        load.restype = ctypes.c_int
    pack = getattr(library, "di_ps_pack_bf16", None)
    if pack is not None:
        pack.argtypes = (
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
        )
        pack.restype = ctypes.c_int
    return operation, apply, aggregate, difference, load, pack


def norm_groups(values: NDArray[Any], groups: NDArray[Any], workers: int) -> bool:
    library = _library()
    if library is None:
        return False
    operation = library[0]
    if (
        values.dtype != np.float32
        or groups.dtype != np.float32
        or not values.flags.c_contiguous
        or not groups.flags.c_contiguous
        or groups.size != (values.size + 1023) // 1024
    ):
        raise ValueError("native norm requires contiguous FP32 group buffers")
    result = operation(values.ctypes.data, values.size, groups.ctypes.data, workers)
    if result:
        raise ArithmeticError("nonfinite FP32 squared norm")
    return True


def apply_bfloat16(current: NDArray[Any], gradient: NDArray[Any], workers: int) -> bool:
    library = _library()
    if library is None:
        return False
    if (
        current.dtype != np.float32
        or gradient.dtype != np.float32
        or not current.flags.c_contiguous
        or not gradient.flags.c_contiguous
        or current.shape != gradient.shape
    ):
        raise ValueError("native BF16 apply requires matching contiguous FP32 arrays")
    result = library[1](current.ctypes.data, gradient.ctypes.data, current.size, workers)
    if result:
        raise ArithmeticError("nonfinite PS update")
    return True


def aggregate_groups(
    current: NDArray[Any],
    contributions: tuple[NDArray[Any], ...],
    weights: tuple[float, ...],
    output: NDArray[Any],
    candidate_groups: tuple[NDArray[Any], ...],
    output_groups: NDArray[Any],
    workers: int,
) -> bool:
    library = _library()
    if library is None or len(contributions) not in (1, 2):
        return False
    arrays = (current, *contributions, output, *candidate_groups, output_groups)
    if (
        len(contributions) != len(weights)
        or len(candidate_groups) != len(contributions)
        or any(x.dtype != np.float32 or not x.flags.c_contiguous for x in arrays)
        or any(x.size != current.size for x in (output, *contributions))
        or any(x.size != (current.size + 1023) // 1024 for x in (*candidate_groups, output_groups))
    ):
        raise ValueError("native aggregation requires matching contiguous FP32 buffers")
    second = contributions[1].ctypes.data if len(contributions) == 2 else 0
    second_groups = candidate_groups[1].ctypes.data if len(candidate_groups) == 2 else 0
    result = library[2](
        current.ctypes.data,
        contributions[0].ctypes.data,
        second,
        weights[0],
        weights[1] if len(weights) == 2 else 0.0,
        current.size,
        output.ctypes.data,
        candidate_groups[0].ctypes.data,
        second_groups,
        output_groups.ctypes.data,
        workers,
    )
    if result:
        raise ArithmeticError("nonfinite native FP32 aggregation")
    return True


def difference_groups(
    current: NDArray[Any], uploaded: NDArray[Any], groups: NDArray[Any], workers: int
) -> bool:
    library = _library()
    if library is None:
        return False
    if (
        current.dtype != np.float32
        or uploaded.dtype != np.float32
        or groups.dtype != np.float32
        or not current.flags.c_contiguous
        or not uploaded.flags.c_contiguous
        or not groups.flags.c_contiguous
        or current.size != uploaded.size
        or groups.size != (current.size + 1023) // 1024
    ):
        raise ValueError("native difference requires matching contiguous FP32 buffers")
    result = library[3](
        current.ctypes.data,
        uploaded.ctypes.data,
        current.size,
        groups.ctypes.data,
        workers,
    )
    if result == 1:
        raise ValueError("nonfinite FP32 input")
    if result:
        raise ArithmeticError("FP32 squared difference overflow")
    return True


def load_source(values: NDArray[Any], destination: NDArray[Any], workers: int) -> bool:
    """Fuse finite checking and exact BF16 expansion/FP32 copy into final storage."""
    if (
        values.dtype not in (np.dtype("<u2"), np.dtype("<f4"))
        or destination.dtype != np.dtype("<f4")
        or not values.flags.c_contiguous
        or not destination.flags.c_contiguous
        or not destination.flags.writeable
        or values.size != destination.size
        or not values.size
        or type(workers) is not int
        or not 1 <= workers <= 16
        or np.shares_memory(values, destination)
    ):
        raise ValueError(
            "source load requires disjoint contiguous BF16/FP32 buffers and 1..16 workers"
        )
    library = _library()
    if library is None or library[4] is None:
        return False
    result = library[4](
        values.ctypes.data, destination.ctypes.data, values.size, values.itemsize, workers
    )
    if result:
        raise ValueError("source tensor contains nonfinite values")
    return True


def pack_bfloat16(values: NDArray[Any], output: NDArray[Any]) -> bool:
    """Return False for old libraries/unsupported views; never materialize a shard."""
    library = _library()
    if library is None or library[5] is None:
        return False
    if values.dtype != np.dtype("<f4") or values.ndim not in (1, 2):
        return False
    if any(stride < 0 or stride % 4 for stride in values.strides):
        return False
    if (
        output.dtype != np.dtype("<u2")
        or not output.flags.c_contiguous
        or not output.flags.writeable
        or output.size != values.size
        or np.shares_memory(values, output)
    ):
        raise ValueError("BF16 pack requires disjoint matching contiguous output")
    if not values.size:
        return True
    rows, columns = (1, values.size) if values.ndim == 1 else values.shape
    row_stride = 0 if values.ndim == 1 else values.strides[0] // 4
    result = library[5](
        values.ctypes.data, output.ctypes.data, rows, columns, row_stride, values.strides[-1] // 4
    )
    if result:
        raise ValueError("nonfinite source tensor or BF16 conversion overflow")
    return True
