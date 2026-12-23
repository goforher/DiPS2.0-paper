"""Explicit NumPy PS numerical adapter, preserving canonical-pairwise-1024-v1."""

from __future__ import annotations

import math
import sys
import threading
import time
from array import array
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any, cast, overload

import numpy as np
from numpy.typing import NDArray

from di_ps.algorithms.canonical import roundAccumulator
from di_ps.algorithms.shard_numerics import AggregationWorkspace, ScalarShardNumerics
from di_ps.contracts.errors import ErrorCode, failure
from di_ps.contracts.training import DType
from di_ps.training.native_ps_norm import aggregate_groups, difference_groups, norm_groups

_BLOCK = 1024 * 1024


def finiteBytes(raw: bytes, dtype: DType) -> bool:
    if dtype not in (DType.FLOAT32, DType.FLOAT64):
        raise failure(ErrorCode.CAPABILITY_UNSUPPORTED, "finite verification requires FP32/FP64")
    return bool(
        np.isfinite(np.frombuffer(raw, dtype="<f4" if dtype is DType.FLOAT32 else "<f8")).all()
    )


def vector(values: Sequence[float], dtype: DType = DType.FLOAT64) -> NDArray[Any]:
    return cast(
        NDArray[Any],
        np.asarray(values, dtype=np.float32 if dtype is DType.FLOAT32 else np.float64),
    )


class NumpyAggregationWorkspace:
    """Caller-owned typed output and bounded scratch; one writer or result borrower.

    A live result lease prevents reuse. Releasing/invalidation fences every ordinary
    value access; failed writes never publish a lease. Size admission belongs to
    the caller, which can inspect requiredBytes before allocating this local object.
    """

    @staticmethod
    def requiredBytes(
        *, capacity: int, maxContributions: int, accumulatorDtype: DType = DType.FLOAT64
    ) -> int:
        if (
            type(capacity) is not int
            or type(maxContributions) is not int
            or not 1 <= capacity <= sys.maxsize // 8
            or not 1 <= maxContributions <= sys.maxsize // 8
            or type(_BLOCK) is not int
            or _BLOCK <= 0
            or _BLOCK % 1024
        ):
            raise failure(ErrorCode.INVALID_ARGUMENT, "invalid aggregation workspace capacity")
        if accumulatorDtype not in (DType.FLOAT32, DType.FLOAT64):
            raise failure(ErrorCode.INVALID_CONFIGURATION, "unsupported workspace dtype")
        width = 4 if accumulatorDtype is DType.FLOAT32 else 8
        block = min(capacity, _BLOCK)
        padded = ((block + 1023) // 1024) * 1024
        total = (
            width * capacity
            + 2 * width * block
            + width * padded
            + width * (padded // 2)
            + padded
            + width * (padded // 1024 + 1)
            + width * maxContributions
        )
        if total > sys.maxsize:
            raise failure(ErrorCode.INVALID_ARGUMENT, "aggregation workspace byte count overflows")
        return total

    def __init__(
        self,
        *,
        capacity: int,
        maxContributions: int,
        accumulatorDtype: DType = DType.FLOAT64,
        normWorkers: int = 4,
    ) -> None:
        self._bufferBytes = self.requiredBytes(
            capacity=capacity,
            maxContributions=maxContributions,
            accumulatorDtype=accumulatorDtype,
        )
        if type(normWorkers) is not int or not 1 <= normWorkers <= 16:
            raise failure(ErrorCode.INVALID_CONFIGURATION, "invalid norm worker count")
        self._normWorkers = normWorkers
        self.dtype = accumulatorDtype
        native = np.float32 if accumulatorDtype is DType.FLOAT32 else np.float64
        self._capacity, self._maxContributions = capacity, maxContributions
        self._block = min(capacity, _BLOCK)
        padded = ((self._block + 1023) // 1024) * 1024
        self._lock = threading.Lock()
        self._generation = 0
        self._leased = False
        self._closed = False
        try:
            self._output = np.empty(capacity, dtype=native)
            self._theta = np.empty(self._block, dtype=native)
            self._difference = np.empty(self._block, dtype=native)
            self._normA = np.empty(padded, dtype=native)
            self._normB = np.empty(padded // 2, dtype=native)
            self._finite = np.empty(padded, dtype=np.bool_)
            self._groups = np.empty(padded // 1024 + 1, dtype=native)
            self._candidates = np.empty(maxContributions, dtype=native)

        except MemoryError as exc:
            raise failure(
                ErrorCode.BACKPRESSURE, "aggregation workspace allocation failed"
            ) from exc

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def maxContributions(self) -> int:
        return self._maxContributions

    @property
    def bufferBytes(self) -> int:
        return self._bufferBytes

    @contextmanager
    def _exclusive(self) -> Iterator[None]:
        if not self._lock.acquire(blocking=False):
            raise failure(ErrorCode.BACKPRESSURE, "aggregation workspace is already in use")
        try:
            if self._closed:
                raise failure(ErrorCode.FENCED, "aggregation workspace is closed")
            yield
        finally:
            self._lock.release()

    def invalidate(self) -> None:
        """Revoke an idle result; never race a running computation or scoped borrow."""
        with self._exclusive():
            self._generation += 1
            self._leased = False

    def close(self) -> None:
        """Release this caller's storage only after its result lease has ended."""
        if self._closed:
            return
        with self._exclusive():
            if self._leased:
                raise failure(ErrorCode.BACKPRESSURE, "aggregation result lease is still retained")
            self._closed = True
            self._generation += 1
            # Clear all local owners. Escaping a borrow's ndarray is prohibited.
            empty = np.empty(0, dtype=self._output.dtype)
            self._output = self._theta = self._difference = empty
            self._normA = self._normB = self._groups = self._candidates = empty
            self._finite = np.empty(0, dtype=np.bool_)

    def _allFinite(self, values: NDArray[Any]) -> bool:
        flags = self._finite[: values.size]
        np.isfinite(values, out=flags)
        return bool(flags.all())

    def _norm(self, values: NDArray[Any], total: float, *, final: bool) -> float:
        if not final and values.size % 1024:
            raise ValueError("nonfinal block splits a canonical norm group")
        padded = ((values.size + 1023) // 1024) * 1024
        group_count = padded // 1024
        groups = self._groups[: group_count + 1]
        try:
            native = (
                self.dtype is DType.FLOAT32
                and values.size >= _BLOCK
                and norm_groups(values, groups[1:], self._normWorkers)
            )
        except ArithmeticError as exc:
            raise failure(ErrorCode.NON_FINITE_UPDATE, "canonical squared norm overflow") from exc
        if not native:
            squared = self._normA[:padded]
            np.multiply(values, values, out=squared[: values.size])
            if not self._allFinite(squared[: values.size]):
                raise failure(ErrorCode.NON_FINITE_UPDATE, "canonical squared norm overflow")
            squared[values.size :].fill(0.0)
            rows = squared.reshape(-1, 1024)
            target = self._normB
            while rows.shape[1] > 1:
                following = target[: rows.size // 2].reshape(rows.shape[0], rows.shape[1] // 2)
                np.add(rows[:, ::2], rows[:, 1::2], out=following)
                rows = following
                target = self._normA if target is self._normB else self._normB
            groups[1:] = rows[:, 0]
        groups[0] = total
        np.add.accumulate(groups, dtype=groups.dtype, out=groups)
        return roundAccumulator(float(groups[-1]), self.dtype)

    def _sumGroups(self, values: NDArray[Any], total: float) -> float:
        groups = self._groups[: values.size + 1]
        groups[0] = total
        groups[1:] = values
        np.add.accumulate(groups, dtype=groups.dtype, out=groups)
        return roundAccumulator(float(groups[-1]), self.dtype)


class _LeasedValues(Sequence[float]):
    def __init__(self, lease: NumpyAggregationLease) -> None:
        self._lease = lease

    def __len__(self) -> int:
        with self._lease._access():
            return self._lease._length

    @overload
    def __getitem__(self, index: int) -> float: ...
    @overload
    def __getitem__(self, index: slice) -> Sequence[float]: ...
    def __getitem__(self, index: int | slice) -> float | Sequence[float]:
        with self._lease._access():
            values = self._lease._workspace._output[: self._lease._length]
            if isinstance(index, slice):
                # Ordinary slices are independent copies. Bulk consumers use borrow.
                typecode = "f" if self._lease._workspace.dtype is DType.FLOAT32 else "d"
                return array(typecode, values[index])
            return float(values[index])


class NumpyAggregationLease:
    """One successful result, valid until release/invalidate; no implicit ownership.

    borrow yields a readonly zero-copy ndarray while holding the workspace lock.
    The array and all derived views must stay inside that synchronous with block.
    release/reuse/close during a borrow is rejected instead of waiting or overwriting.
    """

    def __init__(
        self,
        *,
        workspace: NumpyAggregationWorkspace,
        generation: int,
        length: int,
        squaredNorm: float,
        weightedCandidateSquaredNorm: float,
    ) -> None:
        self._workspace, self._generation, self._length = workspace, generation, length
        self._squaredNorm = squaredNorm
        self._weightedCandidateSquaredNorm = weightedCandidateSquaredNorm
        self._released = False
        self._values = _LeasedValues(self)

    @contextmanager
    def _access(self) -> Iterator[None]:
        with self._workspace._exclusive():
            if (
                self._released
                or not self._workspace._leased
                or self._generation != self._workspace._generation
            ):
                raise failure(ErrorCode.FENCED, "aggregation result lease is no longer valid")
            yield

    @property
    def values(self) -> Sequence[float]:
        with self._access():
            return self._values

    @property
    def squaredNorm(self) -> float:
        with self._access():
            return self._squaredNorm

    @property
    def weightedCandidateSquaredNorm(self) -> float:
        with self._access():
            return self._weightedCandidateSquaredNorm

    @contextmanager
    def borrow(self) -> Iterator[NDArray[Any]]:
        with self._access():
            view = self._workspace._output[: self._length].view()
            view.flags.writeable = False
            try:
                yield view
            finally:
                del view

    def release(self) -> None:
        if self._released or self._workspace._closed:
            self._released = True
            return
        with self._workspace._exclusive():
            if self._generation == self._workspace._generation:
                self._workspace._leased = False
            self._released = True


class _Norm:
    def __init__(self, dtype: DType = DType.FLOAT64) -> None:
        self.dtype = dtype
        self.total = 0.0

    def addBlock(self, values: NDArray[Any], *, final: bool) -> None:
        # Callers use a whole-stream 1024-multiple block. Tensor boundaries never
        # reset the tree. Only the final block may need zero padding.
        if not final and values.size % 1024:
            raise ValueError("nonfinal block splits a canonical norm group")
        squared = np.multiply(values, values)
        if not bool(np.isfinite(squared).all()):
            raise failure(ErrorCode.NON_FINITE_UPDATE, "canonical squared norm overflow")
        if squared.size % 1024:
            squared = np.pad(squared, (0, 1024 - squared.size % 1024))
        rows = squared.reshape(-1, 1024)
        while rows.shape[1] > 1:
            rows = np.add(rows[:, ::2], rows[:, 1::2])
        # accumulate is a sequential binary64 scan, unlike reduce/np.sum.
        # Seed with the previous block's total so block boundaries do not change
        # the canonical order. All terms are nonnegative: any intermediate
        # overflow remains nonfinite at the end and is rejected below.
        groups = np.empty(rows.shape[0] + 1, dtype=rows.dtype)
        groups[0] = self.total
        groups[1:] = rows[:, 0]
        np.add.accumulate(groups, dtype=groups.dtype, out=groups)
        self.total = roundAccumulator(float(groups[-1]), self.dtype)


class NumpyShardNumerics(ScalarShardNumerics):
    scratchMultiplier = 4

    def __init__(
        self,
        *,
        timings: dict[str, float] | None = None,
        accumulatorDtype: DType = DType.FLOAT64,
    ) -> None:
        super().__init__(accumulatorDtype=accumulatorDtype)
        # Optional local diagnostics; no payloads or authority are recorded.
        self.timings = timings

    def _stamp(self, name: str, started: float) -> float:
        now = time.perf_counter()
        if self.timings is not None:
            self.timings[name] = self.timings.get(name, 0.0) + now - started
        return now

    def differenceNorm(
        self, current: Sequence[float], uploaded: Sequence[float]
    ) -> tuple[bool, float]:
        if len(current) != len(uploaded):
            raise failure(ErrorCode.LAYOUT_GAP, "candidate element counts differ")
        norm = _Norm(self.dtype)
        groups = np.empty(_BLOCK // 1024 + 1, dtype=np.float32)
        for begin in range(0, len(current), _BLOCK):
            end = min(begin + _BLOCK, len(current))
            a, b = vector(current[begin:end], self.dtype), vector(uploaded[begin:end], self.dtype)
            if self.dtype is DType.FLOAT32 and end - begin >= 1024:
                count = (end - begin + 1023) // 1024
                try:
                    native = difference_groups(a, b, groups[1 : count + 1], 4)
                except ValueError:
                    return False, 0.0
                except ArithmeticError as exc:
                    raise failure(
                        ErrorCode.NON_FINITE_UPDATE, "canonical squared norm overflow"
                    ) from exc
                if native:
                    groups[0] = norm.total
                    np.add.accumulate(groups[: count + 1], out=groups[: count + 1])
                    norm.total = roundAccumulator(float(groups[count]), self.dtype)
                    continue
            if not bool(np.isfinite(a).all() and np.isfinite(b).all()):
                return False, 0.0
            norm.addBlock(np.subtract(a, b), final=end == len(current))
        return True, norm.total

    def aggregateInto(
        self,
        current: Sequence[float],
        contributions: Sequence[Sequence[float]],
        weights: Sequence[float],
        *,
        workspace: NumpyAggregationWorkspace,
    ) -> NumpyAggregationLease:
        """Publish a leased result only after every canonical operation succeeds."""
        if workspace.dtype is not self.dtype:
            raise failure(ErrorCode.INVALID_CONFIGURATION, "numerics and workspace dtype differ")
        with workspace._exclusive():
            if workspace._leased:
                raise failure(
                    ErrorCode.BACKPRESSURE, "release the previous aggregation result first"
                )
            workspace._generation += 1
            if (
                len(current) == 0
                or not contributions
                or len(contributions) != len(weights)
                or any(len(c) != len(current) for c in contributions)
            ):
                raise failure(
                    ErrorCode.LAYOUT_GAP, "canonical streams must have identical nonempty coverage"
                )
            if len(current) > workspace.capacity or len(contributions) > workspace.maxContributions:
                raise failure(
                    ErrorCode.BACKPRESSURE, "aggregation exceeds the caller's workspace capacity"
                )
            if any(not math.isfinite(w) or w < 0 for w in weights) or not any(
                w > 0 for w in weights
            ):
                raise failure(ErrorCode.INVALID_ARGUMENT, "invalid frozen weights")
            candidates = workspace._candidates[: len(contributions)]
            candidates.fill(0.0)
            rounded_weights = tuple(roundAccumulator(w, self.dtype) for w in weights)
            total = 0.0
            source = memoryview(current) if isinstance(current, array) else current
            for begin in range(0, len(current), workspace._block):
                end = min(begin + workspace._block, len(current))
                size, final = end - begin, end == len(current)
                started = time.perf_counter()
                if self.dtype is DType.FLOAT32 and len(contributions) <= 2 and size >= 1024:
                    theta_native = vector(source[begin:end], self.dtype)
                    uploaded_native = tuple(
                        vector(contribution[begin:end], self.dtype)
                        for contribution in contributions
                    )
                    count_groups = (size + 1023) // 1024
                    candidate_groups = (
                        workspace._normA[:count_groups],
                        workspace._normB[:count_groups],
                    )[: len(contributions)]
                    output_groups = workspace._groups[1 : count_groups + 1]
                    try:
                        fused = aggregate_groups(
                            theta_native,
                            uploaded_native,
                            rounded_weights,
                            workspace._output[begin:end],
                            candidate_groups,
                            output_groups,
                            workspace._normWorkers,
                        )
                    except ArithmeticError as exc:
                        raise failure(
                            ErrorCode.NON_FINITE_UPDATE, "canonical FP32 aggregation overflow"
                        ) from exc
                    if fused:
                        total = workspace._sumGroups(output_groups, total)
                        if len(contributions) == 1 and rounded_weights == (1.0,):
                            candidates[0] = total
                        else:
                            for i, values in enumerate(candidate_groups):
                                candidates[i] = workspace._sumGroups(values, float(candidates[i]))
                        self._stamp("nativeAggregateSeconds", started)
                        continue
                if self.dtype is DType.FLOAT32:
                    # Canonical FP32 storage can be borrowed for this block. It
                    # remains read-only throughout subtraction and norm checks.
                    theta = vector(source[begin:end], self.dtype)
                else:
                    theta = workspace._theta[:size]
                    np.copyto(theta, source[begin:end], casting="unsafe")
                if not workspace._allFinite(theta):
                    raise failure(ErrorCode.NON_FINITE_UPDATE, "nonfinite current parameters")
                # The unpublished output block itself is the accumulation buffer.
                # The exclusive writer owns it until the complete lease is published.
                aggregate = workspace._output[begin:end]
                aggregate.fill(0.0)
                difference = workspace._difference[:size]
                started = self._stamp("promoteCurrentSeconds", started)
                for i, (contribution, weight) in enumerate(
                    zip(contributions, rounded_weights, strict=True)
                ):
                    if self.dtype is DType.FLOAT32:
                        np.subtract(
                            theta,
                            vector(contribution[begin:end], self.dtype),
                            out=difference,
                        )
                    else:
                        np.subtract(theta, contribution[begin:end], out=difference)
                    started = self._stamp("differenceSeconds", started)
                    candidates[i] = workspace._norm(difference, float(candidates[i]), final=final)
                    started = self._stamp("candidateNormSeconds", started)
                    # Exact contributor order, with separate rounded multiply/add.
                    np.multiply(difference, weight, out=difference)
                    np.add(aggregate, difference, out=aggregate)
                    started = self._stamp("weightedSumSeconds", started)
                total = workspace._norm(aggregate, total, final=final)
                self._stamp("aggregateNormSeconds", started)
            legacy = 0.0
            for weight, candidate in zip(rounded_weights, candidates, strict=True):
                scalar_term = roundAccumulator(weight * weight, self.dtype)
                scalar_term = roundAccumulator(scalar_term * float(candidate), self.dtype)
                legacy = roundAccumulator(legacy + scalar_term, self.dtype)
            lease = NumpyAggregationLease(
                workspace=workspace,
                generation=workspace._generation,
                length=len(current),
                squaredNorm=total,
                weightedCandidateSquaredNorm=legacy,
            )
            workspace._leased = True
            return lease

    def aggregate(
        self,
        current: Sequence[float],
        contributions: Sequence[Sequence[float]],
        weights: Sequence[float],
    ) -> tuple[Sequence[float], float, float]:
        if (
            len(current) == 0
            or not contributions
            or len(contributions) != len(weights)
            or any(len(c) != len(current) for c in contributions)
        ):
            raise failure(
                ErrorCode.LAYOUT_GAP, "canonical streams must have identical nonempty coverage"
            )
        if any(not math.isfinite(w) or w < 0 for w in weights) or not any(w > 0 for w in weights):
            raise failure(ErrorCode.INVALID_ARGUMENT, "invalid frozen weights")
        started = time.perf_counter()
        native = np.float32 if self.dtype is DType.FLOAT32 else np.float64
        output = array("f" if self.dtype is DType.FLOAT32 else "d", [0.0]) * len(current)
        output_view = np.frombuffer(output, dtype=native)
        difference_scratch = np.empty(min(_BLOCK, len(current)), dtype=native)
        aggregate_scratch = np.empty_like(difference_scratch)
        self._stamp("allocateSeconds", started)
        norm, candidates = _Norm(self.dtype), [_Norm(self.dtype) for _ in contributions]
        rounded_weights = tuple(roundAccumulator(w, self.dtype) for w in weights)
        for begin in range(0, len(current), _BLOCK):
            end = min(begin + _BLOCK, len(current))
            started = time.perf_counter()
            theta = vector(current[begin:end], self.dtype)
            if not bool(np.isfinite(theta).all()):
                raise failure(ErrorCode.NON_FINITE_UPDATE, "nonfinite current parameters")
            aggregate = aggregate_scratch[: end - begin]
            aggregate.fill(0.0)
            difference = difference_scratch[: end - begin]
            started = self._stamp("promoteCurrentSeconds", started)
            for i, (contribution, weight) in enumerate(
                zip(contributions, rounded_weights, strict=True)
            ):
                np.subtract(theta, vector(contribution[begin:end], self.dtype), out=difference)
                started = self._stamp("differenceSeconds", started)
                candidates[i].addBlock(difference, final=end == len(current))
                started = self._stamp("candidateNormSeconds", started)
                # Deliberately separate multiply and add, never FMA.
                np.multiply(difference, weight, out=difference)
                np.add(aggregate, difference, out=aggregate)
                started = self._stamp("weightedSumSeconds", started)
            norm.addBlock(aggregate, final=end == len(current))
            started = self._stamp("aggregateNormSeconds", started)
            output_view[begin:end] = aggregate
            self._stamp("outputWriteSeconds", started)
        legacy = 0.0
        for weight, candidate in zip(rounded_weights, candidates, strict=True):
            scalar_term = roundAccumulator(weight * weight, self.dtype)
            scalar_term = roundAccumulator(scalar_term * candidate.total, self.dtype)
            legacy = roundAccumulator(legacy + scalar_term, self.dtype)
        return output, norm.total, legacy

    def scaledBytes(self, values: Sequence[float], begin: int, count: int, scale: float) -> bytes:
        if isinstance(values, _LeasedValues):
            with values._lease.borrow() as borrowed:
                result = np.multiply(
                    borrowed[begin : begin + count], roundAccumulator(scale, self.dtype)
                )
                if not bool(np.isfinite(result).all()):
                    raise failure(ErrorCode.NON_FINITE_UPDATE, "scaled gradient is nonfinite")
                return result.astype(
                    "<f4" if self.dtype is DType.FLOAT32 else "<f8", copy=False
                ).tobytes()
        # array slicing copies; a memoryview keeps the owned output alive and
        # only the requested scaled block is allocated.
        source = memoryview(values) if isinstance(values, array) else values
        result = np.multiply(
            vector(source[begin : begin + count], self.dtype),
            roundAccumulator(scale, self.dtype),
        )
        if not bool(np.isfinite(result).all()):
            raise failure(ErrorCode.NON_FINITE_UPDATE, "scaled gradient is nonfinite")
        return result.astype("<f4" if self.dtype is DType.FLOAT32 else "<f8", copy=False).tobytes()


class _NumpySessionWorkspace:
    """Bind the existing numerical kernel to the SDK-free session ownership port."""

    def __init__(self, numerics: NumpyShardNumerics, workspace: NumpyAggregationWorkspace) -> None:
        self._numerics, self._workspace = numerics, workspace

    @property
    def capacity(self) -> int:
        return self._workspace.capacity

    @property
    def maxContributions(self) -> int:
        return self._workspace.maxContributions

    @property
    def bufferBytes(self) -> int:
        return self._workspace.bufferBytes

    def aggregate(
        self,
        current: Sequence[float],
        contributions: Sequence[Sequence[float]],
        weights: Sequence[float],
    ) -> NumpyAggregationLease:
        return self._numerics.aggregateInto(
            current, contributions, weights, workspace=self._workspace
        )

    def close(self) -> None:
        self._workspace.close()


class NumpyAggregationWorkspaceFactory:
    """Opt-in production reuse; allocation follows the caller's budget reservation."""

    def __init__(self, *, numerics: NumpyShardNumerics) -> None:
        self._numerics = numerics

    def requiredBytes(self, *, capacity: int, maxContributions: int) -> int:
        return NumpyAggregationWorkspace.requiredBytes(
            capacity=capacity,
            maxContributions=maxContributions,
            accumulatorDtype=self._numerics.dtype,
        )

    def create(self, *, capacity: int, maxContributions: int) -> AggregationWorkspace:
        return _NumpySessionWorkspace(
            self._numerics,
            NumpyAggregationWorkspace(
                capacity=capacity,
                maxContributions=maxContributions,
                accumulatorDtype=self._numerics.dtype,
            ),
        )
