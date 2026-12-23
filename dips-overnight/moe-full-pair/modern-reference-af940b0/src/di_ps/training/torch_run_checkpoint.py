"""Explicit complete checkpoints for the standalone Megatron TP training runner.

Files are accepted only after the supervisor verifies the generation manifest.
The payload uses the restricted Torch loader and contains no pickled custom types.
"""

from __future__ import annotations

import hashlib
import os
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

_FORMAT = 1
_SCALER = {"enabled": False, "reason": "native-fp32"}
_REQUIRED = {
    "format",
    "model",
    "optimizer",
    "scheduler",
    "scaler",
    "rng",
    "localStep",
    "exampleCursor",
    "version",
    "identity",
    "jobId",
    "rank",
    "tp",
}


def _integer(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"checkpoint {name} must be a nonnegative integer")
    return value


def capture_rng(tracker: Any, device: int | None) -> dict[str, Any]:
    numpy_state: Any = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": torch.tensor(numpy_state[1].astype(np.int64)),
            "position": int(numpy_state[2]),
            "hasGaussian": int(numpy_state[3]),
            "cachedGaussian": float(numpy_state[4]),
        },
        "torchCPU": torch.get_rng_state(),
        "cuda": None if device is None else torch.cuda.get_rng_state(device),
        "megatron": {name: value.clone() for name, value in tracker.get_states().items()},
    }


def _validate_portable_rng(state: Any) -> None:
    if not isinstance(state, dict) or set(state) != {
        "python",
        "numpy",
        "torchCPU",
        "cuda",
        "megatron",
    }:
        raise ValueError("checkpoint RNG state is incomplete")
    # Validate using detached generators: rejection must not advance live RNGs.
    random.Random().setstate(state["python"])
    numpy_state = state["numpy"]
    if not isinstance(numpy_state, dict) or set(numpy_state) != {
        "algorithm",
        "keys",
        "position",
        "hasGaussian",
        "cachedGaussian",
    }:
        raise ValueError("checkpoint NumPy RNG state is incomplete")
    keys = numpy_state["keys"]
    if not isinstance(keys, torch.Tensor) or keys.dtype != torch.int64 or keys.shape != (624,):
        raise ValueError("checkpoint NumPy RNG key geometry differs")
    if bool(((keys < 0) | (keys > 0xFFFFFFFF)).any()):
        raise ValueError("checkpoint NumPy RNG key outside uint32")
    np.random.RandomState().set_state(_numpy_rng_tuple(numpy_state))
    cpu = state["torchCPU"]
    if not isinstance(cpu, torch.Tensor) or cpu.dtype != torch.uint8 or cpu.ndim != 1:
        raise ValueError("checkpoint Torch CPU RNG state differs")
    torch.Generator(device="cpu").set_state(cpu)
    if not isinstance(state["megatron"], dict):
        raise ValueError("checkpoint Megatron RNG state differs")
    for name, value in state["megatron"].items():
        if (
            not isinstance(name, str)
            or not isinstance(value, torch.Tensor)
            or (value.dtype != torch.uint8 or value.ndim != 1 or value.numel() == 0)
        ):
            raise ValueError("checkpoint Megatron RNG stream is invalid")


def _validate_rng(state: Any, tracker: Any, device: int | None) -> None:
    _validate_portable_rng(state)
    cuda = state["cuda"]
    if device is None:
        if cuda is not None:
            raise ValueError("checkpoint CUDA RNG cannot restore on a CPU runner")
    elif (
        not isinstance(cuda, torch.Tensor)
        or cuda.dtype != torch.uint8
        or cuda.shape != (torch.cuda.get_rng_state(device).shape)
    ):
        raise ValueError("checkpoint CUDA RNG state differs")
    native = state["megatron"]
    current = tracker.get_states()
    if not isinstance(native, dict) or set(native) != set(current):
        raise ValueError("checkpoint Megatron RNG streams differ")
    for name, value in native.items():
        if not isinstance(value, torch.Tensor) or value.dtype != torch.uint8:
            raise ValueError(f"checkpoint Megatron RNG stream {name} is invalid")
        if value.shape != current[name].shape:
            raise ValueError(f"checkpoint Megatron RNG stream {name} geometry differs")


def _numpy_rng_tuple(state: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        state["algorithm"],
        state["keys"].numpy().astype(np.uint32),
        state["position"],
        state["hasGaussian"],
        state["cachedGaussian"],
    )


def restore_rng(state: Mapping[str, Any], tracker: Any, device: int | None) -> None:
    """Run last, after constructing/loading the model, optimizer and scheduler."""
    random.setstate(state["python"])
    np.random.set_state(_numpy_rng_tuple(state["numpy"]))
    torch.set_rng_state(state["torchCPU"])
    if device is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    tracker.set_states({name: value.clone() for name, value in state["megatron"].items()})


def _validate_model(saved: Any, model: torch.nn.Module) -> None:
    current = model.state_dict()
    if not isinstance(saved, dict) or set(saved) != set(current):
        raise ValueError("checkpoint model keys differ")
    for name, value in saved.items():
        target = current[name]
        if isinstance(target, torch.Tensor):
            if not isinstance(value, torch.Tensor) or (
                value.shape != target.shape or value.dtype != target.dtype
            ):
                raise ValueError(f"checkpoint model tensor {name} geometry/dtype differs")
        elif value != target:
            raise ValueError(f"checkpoint model extra state {name} differs")


def _validate_optimizer(saved: Any, optimizer: torch.optim.Optimizer, step: int) -> None:
    if not isinstance(saved, dict) or set(saved) != {"state", "param_groups"}:
        raise ValueError("checkpoint optimizer state is incomplete")
    groups = saved["param_groups"]
    if not isinstance(groups, list) or len(groups) != len(optimizer.param_groups):
        raise ValueError("checkpoint optimizer groups differ")
    expected_ids: set[int] = set()
    for group, current in zip(groups, optimizer.param_groups, strict=True):
        if set(group) != set(current) or len(group["params"]) != len(current["params"]):
            raise ValueError("checkpoint optimizer parameter groups differ")
        for key in current.keys() - {"params"}:
            if group[key] != current[key]:
                raise ValueError(f"checkpoint optimizer setting {key} differs")
        for parameter_id, parameter in zip(group["params"], current["params"], strict=True):
            if type(parameter_id) is not int or parameter_id in expected_ids:
                raise ValueError("checkpoint optimizer parameter ids are invalid")
            expected_ids.add(parameter_id)
            state = saved["state"].get(parameter_id)
            if step == 0 and state is None:
                continue
            if not isinstance(state, dict) or set(state) != {"step", "exp_avg", "exp_avg_sq"}:
                raise ValueError("checkpoint AdamW state is incomplete")
            counter = state["step"]
            if (
                not isinstance(counter, torch.Tensor)
                or counter.numel() != 1
                or counter.item() != step
            ):
                raise ValueError("checkpoint optimizer step differs")
            for key in ("exp_avg", "exp_avg_sq"):
                value = state[key]
                if not isinstance(value, torch.Tensor) or (
                    value.shape != parameter.shape or value.dtype != parameter.dtype
                ):
                    raise ValueError(f"checkpoint optimizer {key} tensor geometry/dtype differs")
    if set(saved["state"]) != (expected_ids if step else set()):
        raise ValueError("checkpoint optimizer contains missing or extra parameter states")


def _validate_components(
    state: Any, accumulation: int, expected_progress: Mapping[str, int] | None
) -> dict[str, int]:
    if (
        not isinstance(state, dict)
        or type(state.get("format")) is not int
        or state["format"] not in (1, 2, 3, 4)
        or set(state)
        != (
            _REQUIRED
            if state["format"] == 1
            else _REQUIRED
            | ({"pp", "dp"} if state["format"] == 2 else {"pp", "dp", "ep", "cp"})
            | ({"etp", "moeExpertBackend", "moeTokenDispatcher"} if state["format"] == 4 else set())
        )
    ):
        raise ValueError("checkpoint rank format/components differ")
    progress = {key: _integer(state[key], key) for key in ("localStep", "exampleCursor", "version")}
    if progress["exampleCursor"] != progress["localStep"] * accumulation:
        raise ValueError("checkpoint data cursor differs from completed steps")
    if expected_progress is not None and progress != dict(expected_progress):
        raise ValueError("checkpoint rank progress differs from generation manifest")
    if state["scaler"] != _SCALER:
        raise ValueError("checkpoint scaler state is missing or incompatible")
    model = state["model"]
    if not isinstance(model, dict) or not model:
        raise ValueError("checkpoint model is missing")
    for name, value in model.items():
        if not isinstance(name, str) or (value is not None and not isinstance(value, torch.Tensor)):
            raise ValueError("checkpoint model state contains an unsupported component")
        if isinstance(value, torch.Tensor) and (value.dtype != torch.float32 or value.numel() == 0):
            raise ValueError("checkpoint native FP32 model tensor geometry/dtype differs")
    optimizer = state["optimizer"]
    if not isinstance(optimizer, dict) or set(optimizer) != {"state", "param_groups"}:
        raise ValueError("checkpoint optimizer state is incomplete")
    if not isinstance(optimizer["state"], dict) or not isinstance(optimizer["param_groups"], list):
        raise ValueError("checkpoint optimizer component types differ")
    expected_ids = []
    for group in optimizer["param_groups"]:
        if not isinstance(group, dict) or not isinstance(group.get("params"), list):
            raise ValueError("checkpoint optimizer parameter group is incomplete")
        expected_ids.extend(group["params"])
    if not expected_ids or any(type(value) is not int for value in expected_ids):
        raise ValueError("checkpoint optimizer parameter ids are missing")
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("checkpoint optimizer parameter ids are duplicated")
    step = progress["localStep"]
    if set(optimizer["state"]) != (set(expected_ids) if step else set()):
        raise ValueError("checkpoint optimizer tensor states are missing or extra")
    for value in optimizer["state"].values():
        if not isinstance(value, dict) or set(value) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("checkpoint AdamW state is incomplete")
        counter, avg, square = value["step"], value["exp_avg"], value["exp_avg_sq"]
        if not isinstance(counter, torch.Tensor) or counter.numel() != 1 or counter.item() != step:
            raise ValueError("checkpoint AdamW completed step differs")
        if (
            not isinstance(avg, torch.Tensor)
            or not isinstance(square, torch.Tensor)
            or (
                avg.shape != square.shape or avg.dtype != torch.float32 or square.dtype != avg.dtype
            )
        ):
            raise ValueError("checkpoint AdamW moment geometry/dtype differs")
    scheduler = state["scheduler"]
    if not isinstance(scheduler, dict) or not {
        "base_lrs",
        "last_epoch",
        "_step_count",
        "_last_lr",
        "lr_lambdas",
    }.issubset(scheduler):
        raise ValueError("checkpoint constant scheduler is incomplete")
    if scheduler["last_epoch"] != step or scheduler["_step_count"] != step + 1:
        raise ValueError("checkpoint scheduler completed step differs")
    rng = state["rng"]
    if not isinstance(rng, dict) or set(rng) != {"python", "numpy", "torchCPU", "cuda", "megatron"}:
        raise ValueError("checkpoint RNG components are missing")
    _validate_portable_rng(rng)
    # CUDA byte vectors are inspectable without initializing CUDA.
    for key in ("torchCPU", "cuda"):
        value = rng[key]
        if key == "cuda" and value is None:
            continue
        if not isinstance(value, torch.Tensor) or value.dtype != torch.uint8 or value.ndim != 1:
            raise ValueError(f"checkpoint {key} RNG state differs")
    if not isinstance(rng["megatron"], dict):
        raise ValueError("checkpoint Megatron RNG state differs")
    return progress


def validate_checkpoint_file(
    path: Path,
    *,
    identity: str,
    job_id: str,
    rank: int,
    tp: int,
    pp: int = 1,
    dp: int = 1,
    ep: int = 1,
    cp: int = 1,
    etp: int | None = None,
    moe_expert_backend: str = "sequential",
    moe_token_dispatcher: str = "allgather",
    version: int,
    accumulation: int,
    expected_progress: Mapping[str, int] | None = None,
    require_cuda: bool = False,
) -> dict[str, int]:
    """CPU-only preflight; exact native shapes are checked by the owning Worker."""
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    progress = _validate_components(state, accumulation, expected_progress)
    if any(
        type(state.get(k, 1)) is not int or state.get(k, 1) != v
        for k, v in (("pp", pp), ("dp", dp), ("ep", ep), ("cp", cp))
    ):
        raise ValueError("checkpoint PP/DP/EP/CP layout differs; resharding is not implicit")
    if (
        type(state.get("etp", state["tp"])) is not int
        or state.get("etp", state["tp"]) != (tp if etp is None else etp)
        or state.get("moeExpertBackend", "sequential") != moe_expert_backend
        or state.get("moeTokenDispatcher", "allgather") != moe_token_dispatcher
    ):
        raise ValueError(
            "checkpoint expert TP/backend/dispatcher differs; conversion is not implicit"
        )
    if require_cuda and (state["rng"]["cuda"] is None or not state["rng"]["megatron"]):
        raise ValueError("checkpoint CUDA/Megatron RNG streams are missing")
    for key, expected in {
        "identity": identity,
        "jobId": job_id,
        "rank": rank,
        "tp": tp,
        "version": version,
    }.items():
        if state[key] != expected or type(state[key]) is not type(expected):
            raise ValueError(f"checkpoint {key} differs")
    return progress


def load_rank_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    tracker: Any,
    device: int | None,
    identity: str,
    job_id: str,
    rank: int,
    tp: int,
    pp: int = 1,
    dp: int = 1,
    ep: int = 1,
    cp: int = 1,
    etp: int | None = None,
    moe_expert_backend: str = "sequential",
    moe_token_dispatcher: str = "allgather",
    version: int,
    accumulation: int,
    expected_progress: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Strict local continuation: all components required, no global fallback."""
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        not isinstance(state, dict)
        or type(state.get("format")) is not int
        or state["format"] not in (1, 2, 3, 4)
        or set(state)
        != (
            _REQUIRED
            if state["format"] == 1
            else _REQUIRED
            | ({"pp", "dp"} if state["format"] == 2 else {"pp", "dp", "ep", "cp"})
            | ({"etp", "moeExpertBackend", "moeTokenDispatcher"} if state["format"] == 4 else set())
        )
    ):
        raise ValueError("checkpoint rank format/components differ")
    for key, expected in {
        "identity": identity,
        "jobId": job_id,
        "rank": rank,
        "tp": tp,
        "version": version,
    }.items():
        if state[key] != expected or type(state[key]) is not type(expected):
            raise ValueError(f"checkpoint {key} differs")
    progress = _validate_components(state, accumulation, expected_progress)
    if any(
        type(state.get(k, 1)) is not int or state.get(k, 1) != v
        for k, v in (("pp", pp), ("dp", dp), ("ep", ep), ("cp", cp))
    ):
        raise ValueError("checkpoint PP/DP/EP/CP layout differs; resharding is not implicit")
    if (
        type(state.get("etp", state["tp"])) is not int
        or state.get("etp", state["tp"]) != (tp if etp is None else etp)
        or state.get("moeExpertBackend", "sequential") != moe_expert_backend
        or state.get("moeTokenDispatcher", "allgather") != moe_token_dispatcher
    ):
        raise ValueError(
            "checkpoint expert TP/backend/dispatcher differs; conversion is not implicit"
        )
    step, cursor = progress["localStep"], progress["exampleCursor"]
    if cursor != step * accumulation:
        raise ValueError("checkpoint data cursor differs from completed steps")
    if state["scaler"] != _SCALER:
        raise ValueError("checkpoint scaler policy differs from native FP32 runner")
    _validate_model(state["model"], model)
    _validate_optimizer(state["optimizer"], optimizer, step)
    saved_scheduler = state["scheduler"]
    if not isinstance(saved_scheduler, dict) or set(saved_scheduler) != set(scheduler.state_dict()):  # type: ignore[no-untyped-call]
        raise ValueError("checkpoint scheduler state is incomplete")
    if saved_scheduler.get("last_epoch") != step or saved_scheduler.get("_step_count") != step + 1:
        raise ValueError("checkpoint scheduler step differs")
    for key, expected in scheduler.state_dict().items():  # type: ignore[no-untyped-call]
        if key not in {"last_epoch", "_step_count"} and saved_scheduler[key] != expected:
            raise ValueError(f"checkpoint constant scheduler setting {key} differs")
    _validate_rng(state["rng"], tracker, device)
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(saved_scheduler)
    restore_rng(state["rng"], tracker, device)
    return {"localStep": step, "exampleCursor": cursor, "version": version}


def save_rank_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    tracker: Any,
    device: int | None,
    identity: str,
    job_id: str,
    rank: int,
    tp: int,
    pp: int = 1,
    dp: int = 1,
    ep: int = 1,
    cp: int = 1,
    etp: int | None = None,
    moe_expert_backend: str = "sequential",
    moe_token_dispatcher: str = "allgather",
    version: int,
    local_step: int,
    example_cursor: int,
) -> dict[str, Any]:
    """Called at an optimizer-step boundary, after all transfers have completed."""
    state = {
        "format": (3 if ep != 1 or cp != 1 else (_FORMAT if pp == dp == 1 else 2)),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),  # type: ignore[no-untyped-call]
        "scaler": dict(_SCALER),
        "rng": capture_rng(tracker, device),
        "localStep": local_step,
        "exampleCursor": example_cursor,
        "version": version,
        "identity": identity,
        "jobId": job_id,
        "rank": rank,
        "tp": tp,
    }
    if (
        (etp is not None and etp != tp)
        or moe_expert_backend != "sequential"
        or moe_token_dispatcher != "allgather"
    ):
        state["format"] = 4
        state.update(
            etp=tp if etp is None else etp,
            moeExpertBackend=moe_expert_backend,
            moeTokenDispatcher=moe_token_dispatcher,
        )
    if state["format"] >= 2:
        state.update(pp=pp, dp=dp)
    if state["format"] >= 3:
        state.update(ep=ep, cp=cp)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pt.tmp")
    from di_ps.distributed.checkpoint_files import HashingWriter, describe

    with temporary.open("xb") as stream:
        writer = HashingWriter(stream)
        torch.save(state, writer)
        writer.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    from di_ps.distributed.checkpoint_files import fsync_directory

    fsync_directory(path.parent.parent)
    fsync_directory(path.parent.parent.parent)
    return describe(path, writer.sha.hexdigest(), writer.size)


def state_digest(value: Any) -> str:
    """Opt-in test evidence only; scans full tensors, never in normal training."""
    digest = hashlib.sha256()

    def update(item: Any) -> None:
        if isinstance(item, torch.Tensor):
            cpu = item.detach().cpu().contiguous()
            digest.update(str((str(cpu.dtype), tuple(cpu.shape))).encode())
            digest.update(memoryview(cast(Any, cpu.reshape(-1).view(torch.uint8).numpy())))
        elif isinstance(item, dict):
            for key in sorted(item, key=lambda key: (type(key).__name__, str(key))):
                update(key)
                update(item[key])
        elif isinstance(item, list | tuple):
            digest.update(type(item).__name__.encode())
            for nested in item:
                update(nested)
        elif item is None or isinstance(item, str | int | float | bool):
            digest.update(repr(item).encode())
        else:
            raise ValueError(f"unsupported state digest type: {type(item).__name__}")

    update(value)
    return digest.hexdigest()
