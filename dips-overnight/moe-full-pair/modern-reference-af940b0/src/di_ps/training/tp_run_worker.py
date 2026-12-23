"""Installed Megatron tensor-parallel SFT Worker with explicit complete resume.

Launch through ``di-ps train``; the supervisor supplies DI_PS_TRAIN_MANIFEST.
Each local optimizer step is complete before a PS exchange or checkpoint save.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import random
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from megatron.core import parallel_state  # type: ignore[import-untyped]
from megatron.core.tensor_parallel.random import (  # type: ignore[import-untyped]
    get_cuda_rng_tracker,
    model_parallel_cuda_manual_seed,
)
from numpy.typing import NDArray

from di_ps.models.megatron_parallel import context_batch

# Backwards-compatible imports for callers of the previous runner API.
from di_ps.models.megatron_qwen import build_model  # noqa: E402, F401
from di_ps.models.qwen_layout import native_bindings  # noqa: E402, F401
from di_ps.models.runtime import parameter_layout, training_backend  # noqa: E402
from di_ps.training.host_control import coordinator_request
from di_ps.training.parallel_layout import (
    coordinates,
    expert_coordinates,
    expert_tensor_size,
    owns_parameter,
    parallel_sizes,
    parameter_tensor_coordinates,
    rank_order,
    transfer_ranks,
    world_size,
)
from di_ps.training.torch_run_checkpoint import (
    capture_rng,
    load_rank_checkpoint,
    save_rank_checkpoint,
    state_digest,
)
from di_ps.training.tp_run_pipeline import CudaTransferPool
from di_ps.training.tp_run_wire import connect, recv_json


def exchange(
    manifest: dict[str, Any],
    bindings: dict[str, torch.Tensor],
    rank: int,
    action: str,
    version: int,
    pool: CudaTransferPool,
    model: torch.nn.Module | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    tp, pp, dp, ep, cp = parallel_sizes(manifest)
    tp_rank, _, dp_rank = coordinates(rank, manifest)
    metrics: dict[str, Any] = {"bytes": 0}
    response = None
    layout = parameter_layout(manifest["config"])
    if rank in transfer_ranks(manifest):
        with connect(manifest, rank, action, version) as sock:
            tensors = (
                bindings[name]
                for name, spec in manifest["tensors"].items()
                if name in bindings
                and owns_parameter(name, rank, manifest, manifest["config"], transfer=True)
                and (
                    action == "download"
                    or parameter_tensor_coordinates(name, rank, manifest)[0] == 0
                    or not layout.geometry(
                        name, spec["shape"], *parameter_tensor_coordinates(name, rank, manifest)
                    )[2]
                )
            )
            metrics = pool.transfer(sock, tensors, receive=action == "download")
            response = recv_json(sock)
    if action == "download":
        if model is None:
            raise ValueError("replica installation requires native model parameters")
        for name, parameter in model.named_parameters():
            group = replica_group(name)
            if torch.distributed.get_world_size(group) > 1:
                torch.distributed.broadcast(
                    parameter.data, src=torch.distributed.get_global_rank(group, 0), group=group
                )
    torch.cuda.synchronize()
    return {
        "action": action,
        "version": version,
        "seconds": time.perf_counter() - started,
        "bytes": metrics["bytes"],
        "ack": response,
        "pipeline": metrics,
        "dpReplica": dp_rank,
    }


def control(
    manifest: dict[str, Any], rank: int, action: str, version: int
) -> dict[str, Any] | None:
    if rank != 0:
        return None
    with connect(manifest, rank, action, version) as sock:
        return recv_json(sock)


def _load_train_data(root: Path, sequence_length: int, vocab: int) -> dict[str, NDArray[Any]]:
    with np.load(root / "train.npz", allow_pickle=False) as archive:
        train = {name: archive[name] for name in archive.files}
    if not {"tokens", "masks"}.issubset(train) or set(train) - {"tokens", "masks", "lengths"}:
        raise ValueError("SFT train.npz must contain tokens/masks and optional lengths")
    tokens, masks = train["tokens"], train["masks"]
    if tokens.ndim != 2 or tokens.shape[0] == 0 or tokens.shape[1] != sequence_length + 1:
        raise ValueError("SFT tokens geometry differs")
    if masks.shape != (tokens.shape[0], sequence_length) or not np.isfinite(masks).all():
        raise ValueError("SFT supervision mask geometry differs")
    if tokens.dtype.kind not in "iu" or tokens.min() < 0 or tokens.max() >= vocab:
        raise ValueError("SFT token ids are outside model vocabulary")
    if not ((masks == 0) | (masks == 1)).all() or not bool((masks.sum(axis=1) > 0).all()):
        raise ValueError("each SFT example must contain binary supervised target masks")
    if "lengths" in train:
        lengths = train["lengths"]
        if (
            lengths.shape != (tokens.shape[0],)
            or lengths.dtype.kind not in "iu"
            or (lengths.min() < 2 or lengths.max() > sequence_length + 1)
        ):
            raise ValueError("SFT example lengths differ from tokens geometry")
        padded = np.arange(sequence_length)[None, :] >= lengths[:, None].astype(np.int64) - 1
        if bool(masks[padded].any()):
            raise ValueError("SFT padding positions must not be supervised")
    return train


def _batch_loss(
    model: torch.nn.Module,
    train: dict[str, NDArray[Any]],
    index: int | list[int],
    device: int,
) -> torch.Tensor:
    indices = [index] if isinstance(index, int) else index
    tokens = torch.tensor(train["tokens"][indices].astype(np.int64), device=device)
    mask = torch.tensor(train["masks"][indices].astype(np.float32), device=device)
    positions = (
        torch.arange(tokens.shape[1] - 1, device=device).unsqueeze(0).expand(tokens.shape[0], -1)
    )
    inputs, positions, labels, mask = context_batch(tokens[:, :-1], positions, tokens[:, 1:], mask)
    losses = model(inputs, positions, None, labels=labels)
    return cast(torch.Tensor, (losses.float() * mask).sum())


def sync_norm_gradients(model: torch.nn.Module) -> None:
    parameters = list(model.named_parameters())
    if any(parameter.grad is None for _, parameter in parameters):
        raise ValueError("model has missing gradients")
    gradients = [
        cast(torch.Tensor, parameter.grad)
        for name, parameter in parameters
        if "q_layernorm" in name
        or "k_layernorm" in name
        or getattr(parameter, "sequence_parallel", False)
    ]
    if gradients:
        flat = torch.cat([gradient.reshape(-1) for gradient in gradients])
        torch.distributed.all_reduce(flat, group=parallel_state.get_tensor_model_parallel_group())
        offset = 0
        for gradient in gradients:
            gradient.copy_(flat[offset : offset + gradient.numel()].view_as(gradient))
            offset += gradient.numel()
    if not bool(
        torch.stack(
            [
                torch.isfinite(cast(torch.Tensor, parameter.grad)).all()
                for _, parameter in parameters
            ]
        ).all()
    ):
        raise ValueError("nonfinite gradient")


def pipeline_step(
    model: torch.nn.Module,
    train: dict[str, NDArray[Any]],
    indices: list[int],
    micro_batch: int,
    denominator: int,
    device: int,
) -> float:
    from megatron.core.pipeline_parallel.schedules import get_forward_backward_func

    batches = [indices[at : at + micro_batch] for at in range(0, len(indices), micro_batch)]

    def forward_step(iterator: Any, stage: Any) -> tuple[Any, Any]:
        selected = next(iterator)
        tokens = torch.tensor(train["tokens"][selected].astype(np.int64), device=device)
        mask = torch.tensor(train["masks"][selected].astype(np.float32), device=device)
        positions = (
            torch.arange(tokens.shape[1] - 1, device=device)
            .unsqueeze(0)
            .expand(tokens.shape[0], -1)
        )
        inputs, positions, labels, mask = context_batch(
            tokens[:, :-1], positions, tokens[:, 1:], mask
        )
        output = stage(inputs, positions, None, labels=labels)

        def loss_func(losses: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
            total = (losses.float() * mask).sum()
            return (
                total
                * len(batches)
                / denominator
                / parallel_state.get_context_parallel_world_size(),
                {"sum": total.detach()},
            )

        return output, loss_func

    reduced = get_forward_backward_func()(
        forward_step_func=forward_step,
        data_iterator=iter(batches),
        model=model,
        num_microbatches=len(batches),
        seq_length=train["masks"].shape[1],
        micro_batch_size=micro_batch,
        forward_only=False,
    )
    return sum(float(item["sum"]) for item in reduced)


def replica_group(name: str):
    if ".experts." in name:
        return parallel_state.get_expert_data_parallel_group()
    return parallel_state.get_data_parallel_group(with_context_parallel=True)


def sum_data_parallel_gradients(model: torch.nn.Module) -> None:
    # Losses already use the total supervised-token denominator across DP replicas.
    # SUM (not average) is necessary for uneven supervision masks.
    group = None
    limit = (16 << 20) // 4
    pending: list[torch.Tensor] = []
    count = 0

    def flush() -> None:
        if not pending:
            return
        flat = torch.cat([g.reshape(-1) for g in pending])
        torch.distributed.all_reduce(flat, group=group)
        offset = 0
        for gradient in pending:
            gradient.copy_(flat[offset : offset + gradient.numel()].view_as(gradient))
            offset += gradient.numel()
        pending.clear()

    for name, parameter in model.named_parameters():
        next_group = replica_group(name)
        if next_group is not group:
            flush()
            count = 0
            group = next_group
        if torch.distributed.get_world_size(group) == 1:
            continue
        gradient = parameter.grad
        if gradient is None:
            raise ValueError("missing DP gradient")
        if gradient.numel() >= limit:
            flush()
            count = 0
            flat = gradient.view(-1)
            for at in range(0, flat.numel(), limit):
                torch.distributed.all_reduce(flat[at : at + limit], group=group)
        else:
            if count + gradient.numel() > limit:
                flush()
                count = 0
            pending.append(gradient)
            count += gradient.numel()
    flush()


def _barrier(device: int) -> None:
    torch.distributed.barrier(device_ids=[device])


def run(manifest: dict[str, Any]) -> None:
    rank, device = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    tp, pp, dp, ep, cp = parallel_sizes(manifest)
    if int(os.environ["WORLD_SIZE"]) != world_size(manifest) or rank != device:
        raise ValueError("manifest must match one local TP*PP*DP*CP Worker")
    if manifest.get("transport") != "pipeline":
        raise ValueError("installed TP runner requires bounded TCP pipeline")
    torch.set_num_threads(1)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = manifest.get("allowTF32", False)
    torch.distributed.init_process_group("nccl", timeout=datetime.timedelta(seconds=1800))
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=tp,
        pipeline_model_parallel_size=pp,
        expert_model_parallel_size=ep,
        expert_tensor_parallel_size=expert_tensor_size(manifest),
        context_parallel_size=cp,
        order=rank_order(manifest),
    )
    if (
        parallel_state.get_tensor_model_parallel_rank(),
        parallel_state.get_pipeline_model_parallel_rank(),
        parallel_state.get_data_parallel_rank(),
    ) != coordinates(rank, manifest):
        raise ValueError("Megatron rank order differs from transfer layout")
    if parallel_state.get_expert_tensor_parallel_rank() != rank % expert_tensor_size(manifest) or (
        parallel_state.get_expert_model_parallel_rank(),
        parallel_state.get_expert_data_parallel_rank(),
    ) != expert_coordinates(rank, manifest):
        raise ValueError("Megatron expert rank order differs from transfer layout")
    seed = manifest["seed"]
    random.seed(seed)
    np.random.seed(seed % (1 << 32))
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)
    # Use NCCL for PS result/error fanout too. Allow the PS I/O deadline to
    # expire before the coordination timeout, so RPC errors can reach all ranks.
    control_group = torch.distributed.new_group(
        backend="nccl",
        timeout=datetime.timedelta(seconds=manifest.get("ioTimeoutSeconds", 1800) + 60),
    )
    pool = CudaTransferPool(manifest.get("parameterDtype", "BFLOAT16"))
    try:
        with ExitStack() as cleanup:
            writer = None
            if rank == 0 and manifest.get("tensorboard", False):
                from torch.utils.tensorboard.writer import SummaryWriter

                writer = SummaryWriter(  # type: ignore[no-untyped-call]
                    log_dir=str(Path(manifest["output"]) / "tensorboard"), flush_secs=10
                )
                cleanup.callback(writer.close)
            _train(manifest, rank, tp, device, pool, writer=writer, control_group=control_group)
    finally:
        pool.close()
        torch.distributed.destroy_process_group(control_group)
        parallel_state.destroy_model_parallel()
        torch.distributed.destroy_process_group()


def _train(
    manifest: dict[str, Any],
    rank: int,
    tp: int,
    device: int,
    pool: CudaTransferPool,
    *,
    writer: Any = None,
    control_group: Any = None,
) -> None:
    started = time.perf_counter()
    tp, pp, dp, ep, cp = parallel_sizes(manifest)
    _, pp_rank, dp_rank = coordinates(rank, manifest)
    from di_ps.models.attention import attention_policy

    attention = attention_policy(manifest.get("attentionBackend", "local"), cp)
    backend = training_backend()
    model = backend.build(
        manifest["config"],
        tp,
        device,
        recompute_layers=manifest.get("activationRecomputeLayers", 0),
        pp=pp,
        pp_rank=pp_rank,
        dp=dp,
        ep=ep,
        cp=cp,
        attention_backend=attention["attentionBackend"],
        etp=expert_tensor_size(manifest),
        moe_expert_backend=manifest.get("moeExpertBackend", "sequential"),
        moe_token_dispatcher=manifest.get("moeTokenDispatcher", "allgather"),
    )
    print("ATTENTION_BACKEND " + json.dumps(dict(rank=rank, cp=cp, **attention)), flush=True)
    from di_ps.models.moe import moe_policy

    print(
        "MOE_BACKEND "
        + json.dumps(
            dict(
                rank=rank,
                tp=tp,
                ep=ep,
                etp=expert_tensor_size(manifest),
                expertComputeDtype="bfloat16"
                if manifest.get("moeExpertBackend") == "grouped-gemm"
                else "float32",
                **moe_policy(manifest),
            )
        ),
        flush=True,
    )
    layout = backend.layout()
    bindings = layout.bindings(
        model,
        manifest["config"],
        tp,
        pp,
        pp_rank,
        ep=ep,
        ep_rank=expert_coordinates(rank, manifest)[0],
        etp=expert_tensor_size(manifest),
        moe_expert_backend=manifest.get("moeExpertBackend", "sequential"),
    )
    expected = {
        name
        for name in manifest["tensors"]
        if owns_parameter(name, rank, manifest, manifest["config"])
    }
    if set(bindings) != expected:
        raise ValueError("model canonical tensor names differ from PS layout")
    train = _load_train_data(
        Path(manifest["dataDirectory"]),
        manifest["sequenceLength"],
        manifest["config"]["vocab_size"],
    )
    if "workerIndex" in manifest:
        index, count = manifest["workerIndex"], manifest["workerCount"]
        train = {key: value[index::count] for key, value in train.items()}
        if len(train["tokens"]) == 0:
            raise ValueError("Worker dataset partition is empty")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=manifest["learningRate"],
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01,
        foreach=False,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
    tracker = get_cuda_rng_tracker()
    root = Path(manifest["output"])
    root.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, Any] = {
        "rank": rank,
        "pid": os.getpid(),
        "device": device,
        "tp": tp,
        "pp": pp,
        "dp": dp,
        "ep": ep,
        "cp": cp,
        "parallelRank": list(coordinates(rank, manifest)),
        "attention": attention,
        "etp": expert_tensor_size(manifest),
        "expertComputeDtype": "bfloat16"
        if manifest.get("moeExpertBackend") == "grouped-gemm"
        else "float32",
        "moeExpertBackend": manifest.get("moeExpertBackend", "sequential"),
        "moeTokenDispatcher": manifest.get("moeTokenDispatcher", "allgather"),
        "activationRecomputeLayers": manifest.get("activationRecomputeLayers", 0),
        "microBatchSize": manifest.get("microBatchSize", 1),
        "allowTF32": manifest.get("allowTF32", False),
        "steps": [],
        "transfers": [],
        "formalMetadataCommit": bool(manifest.get("durableCheckpoint")),
        "identity": manifest["identity"],
        "jobId": manifest["jobId"],
    }
    version, step, cursor = manifest["startingVersion"], 0, 0

    def write_progress(phase: str) -> None:
        if rank == 0:
            from di_ps.distributed.common import atomic_json

            atomic_json(
                root / "progress.json",
                dict(
                    localStep=step,
                    exampleCursor=cursor,
                    version=version,
                    phase=phase,
                    updatedUnixTime=time.time(),
                    latest=evidence["steps"][-1] if evidence["steps"] else None,
                ),
            )

    resume = manifest.get("resumeGeneration")
    if resume is not None:
        progress = load_rank_checkpoint(
            Path(resume) / f"rank-{rank}.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            tracker=tracker,
            device=device,
            identity=manifest["identity"],
            job_id=manifest["jobId"],
            rank=rank,
            tp=tp,
            pp=pp,
            dp=dp,
            ep=ep,
            cp=cp,
            etp=expert_tensor_size(manifest),
            moe_expert_backend=manifest.get("moeExpertBackend", "sequential"),
            moe_token_dispatcher=manifest.get("moeTokenDispatcher", "allgather"),
            version=version,
            accumulation=manifest["accumulation"] * manifest.get("microBatchSize", 1) * dp,
            expected_progress=manifest.get("expectedProgress"),
        )
        step, cursor = progress["localStep"], progress["exampleCursor"]
        evidence["source"] = "checkpoint"
    else:
        with torch.no_grad():
            evidence["transfers"].append(
                exchange(manifest, bindings, rank, "download", version, pool, model)
            )
        evidence["source"] = "PS"
    _barrier(device)
    torch.cuda.synchronize()
    evidence["initializationSeconds"] = time.perf_counter() - started
    model.train()
    micro_batch = manifest.get("microBatchSize", 1)
    examples_per_replica = micro_batch * manifest["accumulation"]
    examples_per_step = examples_per_replica * dp
    round_tokens = manifest.get("resumeRoundTokens", 0)

    def checkpoint():
        from di_ps.distributed.checkpoint_files import child_barrier

        directory = Path(manifest["checkpointRoot"]) / str(step)
        entry = save_rank_checkpoint(
            directory / f"rank-{rank}.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            tracker=tracker,
            device=device,
            identity=manifest["identity"],
            job_id=manifest["jobId"],
            rank=rank,
            tp=tp,
            pp=pp,
            dp=dp,
            ep=ep,
            cp=cp,
            etp=expert_tensor_size(manifest),
            moe_expert_backend=manifest.get("moeExpertBackend", "sequential"),
            moe_token_dispatcher=manifest.get("moeTokenDispatcher", "allgather"),
            version=version,
            local_step=step,
            example_cursor=cursor,
        )
        from di_ps.distributed.common import atomic_json, read_json

        atomic_json(directory / f"rank-{rank}.receipt.json", entry)
        _barrier(device)
        files = (
            [read_json(directory / f"rank-{i}.receipt.json") for i in range(world_size(manifest))]
            if rank == 0
            else []
        )
        child_barrier(manifest, step, version, cursor, round_tokens, files, rank=rank)
        _barrier(device)

    from di_ps.distributed.checkpoint_files import checkpoint_due

    if resume is None and checkpoint_due(manifest, 0):
        checkpoint()
    remaining_steps = manifest["stepsToRun"] - (step if manifest.get("resumeStepsAreTotal") else 0)
    for _ in range(remaining_steps):
        indices = [(cursor + i) % len(train["tokens"]) for i in range(examples_per_step)]
        denominator = sum(int(train["masks"][index].sum()) for index in indices)
        local_indices = indices[
            dp_rank * examples_per_replica : (dp_rank + 1) * examples_per_replica
        ]
        _barrier(device)
        torch.cuda.synchronize()
        started, total_loss = time.perf_counter(), 0.0
        optimizer.zero_grad(set_to_none=True)
        backend.begin_step(model, len(local_indices) // micro_batch)
        if pp == 1:
            for at in range(0, len(local_indices), micro_batch):
                loss = _batch_loss(model, train, local_indices[at : at + micro_batch], device)
                (loss / denominator).backward()
                total_loss += float(loss.detach())
        else:
            total_loss = pipeline_step(
                model, train, local_indices, micro_batch, denominator, device
            )
        sync_norm_gradients(model)
        if dp * cp > 1 or expert_tensor_size(manifest) != tp:
            sum_data_parallel_gradients(model)
            if not bool(
                torch.stack([torch.isfinite(p.grad).all() for p in model.parameters()]).all()
            ):
                raise ValueError("nonfinite DP-reduced gradient")
        loss_sum = torch.tensor(total_loss, device=device, dtype=torch.float64)
        if dp * cp > 1:
            torch.distributed.all_reduce(
                loss_sum, group=parallel_state.get_data_parallel_group(with_context_parallel=True)
            )
        if pp > 1:
            torch.distributed.broadcast(
                loss_sum,
                src=parallel_state.get_pipeline_model_parallel_last_rank(),
                group=parallel_state.get_pipeline_model_parallel_group(),
            )
        total_loss = float(loss_sum)
        backend_metrics = backend.step_metrics(model, len(local_indices) // micro_batch)
        optimizer.step()
        scheduler.step()
        torch.cuda.synchronize()
        row = {
            **backend_metrics,
            "step": step,
            "baseVersion": version,
            "loss": total_loss / denominator,
            "examples": len(indices),
            "supervisedTokens": denominator,
            "seconds": time.perf_counter() - started,
        }
        if not math.isfinite(row["loss"]):
            raise ValueError("nonfinite training loss")
        step += 1
        round_tokens += denominator
        manifest["roundTokens"] = round_tokens
        cursor += len(indices)
        evidence["steps"].append(row)
        if rank == 0:
            print("SFT step", json.dumps(row), flush=True)
            if writer is not None:
                writer.add_scalar("train/loss", row["loss"], step)
                if "routerAuxLoss" in row:
                    writer.add_scalar("train/router_aux_loss", row["routerAuxLoss"], step)
                    writer.add_scalar("train/total_loss", row["loss"] + row["routerAuxLoss"], step)
                writer.add_scalar("train/learning_rate", optimizer.param_groups[0]["lr"], step)
                writer.add_scalar("train/step_seconds", row["seconds"], step)
                writer.add_scalar("train/tokens_per_second", denominator / row["seconds"], step)
                writer.add_scalar("train/global_version", version, step)
                writer.add_scalar(
                    "gpu/peak_allocated_gib", torch.cuda.max_memory_allocated() / 2**30, step
                )
                writer.add_scalar(
                    "gpu/peak_reserved_gib", torch.cuda.max_memory_reserved() / 2**30, step
                )
        if step % manifest["stepsPerSync"] == 0:
            write_progress("UPLOADING")
            _barrier(device)
            with torch.no_grad():
                evidence["transfers"].append(
                    exchange(manifest, bindings, rank, "upload", version, pool, model)
                )
            _barrier(device)
            write_progress("WAITING_PS")
            response = coordinator_request(
                lambda base=version: control(manifest, rank, "aggregate", base),
                rank=rank,
                group=control_group,
            )
            if rank == 0:
                if response is None:
                    raise ValueError("PS aggregate did not return a result")
                print("PS version published", json.dumps(response), flush=True)
                if writer is not None:
                    writer.add_scalar("sync/ps_compute_seconds", response["totalSeconds"], step)
            _barrier(device)
            version += 1
            round_tokens = 0
            manifest["roundTokens"] = 0
            write_progress("DOWNLOADING")
            with torch.no_grad():
                evidence["transfers"].append(
                    exchange(manifest, bindings, rank, "download", version, pool, model)
                )
            _barrier(device)
        if checkpoint_due(manifest, step):
            checkpoint()
        write_progress("TRAINING" if step < manifest["stepsToRun"] else "COMPLETING")
    _barrier(device)
    staging = manifest.get("checkpointStaging")
    if staging is not None:
        save_rank_checkpoint(
            Path(staging) / f"rank-{rank}.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            tracker=tracker,
            device=device,
            identity=manifest["identity"],
            job_id=manifest["jobId"],
            rank=rank,
            tp=tp,
            pp=pp,
            dp=dp,
            ep=ep,
            cp=cp,
            etp=expert_tensor_size(manifest),
            moe_expert_backend=manifest.get("moeExpertBackend", "sequential"),
            moe_token_dispatcher=manifest.get("moeTokenDispatcher", "allgather"),
            version=version,
            local_step=step,
            example_cursor=cursor,
        )
        _barrier(device)
        evidence["checkpointSaved"] = True
    else:
        evidence["checkpointSaved"] = False
    evidence.update(
        {
            "localStep": step,
            "exampleCursor": cursor,
            "completedVersion": version,
            "maxCudaAllocatedBytes": torch.cuda.max_memory_allocated(),
            "maxCudaReservedBytes": torch.cuda.max_memory_reserved(),
        }
    )
    if manifest.get("verifyStateDigest", False):
        evidence["modelDigest"] = state_digest(model.state_dict())
        evidence["optimizerDigest"] = state_digest(optimizer.state_dict())
        evidence["schedulerDigest"] = state_digest(scheduler.state_dict())  # type: ignore[no-untyped-call]
        evidence["rngDigest"] = state_digest(capture_rng(tracker, device))
    (root / f"rank-{rank}.json").write_text(json.dumps(evidence, indent=2) + "\n")
    _barrier(device)


def main() -> None:
    manifest = json.loads(Path(os.environ["DI_PS_TRAIN_MANIFEST"]).read_text())
    run(manifest)


if __name__ == "__main__":
    main()
