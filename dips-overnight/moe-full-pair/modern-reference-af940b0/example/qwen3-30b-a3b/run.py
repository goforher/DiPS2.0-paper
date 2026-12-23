"""Qwen3 MoE HF training/synchronization demo, or a tiny synthetic MoE smoke run."""

import argparse
import json
import math
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np

from di_ps.distributed.common import atomic_json, read_json
from di_ps.training.parallel_layout import expert_tensor_size, parallel_sizes, world_size


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--data", type=Path)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--pp", type=int, default=8)
    p.add_argument("--dp", type=int, default=1)
    p.add_argument("--ep", type=int, default=1)
    p.add_argument("--cp", type=int, default=1)
    p.add_argument("--etp", type=int)
    p.add_argument(
        "--moe-expert-backend", choices=["sequential", "grouped-gemm"], default="sequential"
    )
    p.add_argument("--moe-token-dispatcher", choices=["allgather", "alltoall"], default="allgather")
    p.add_argument("--attention-backend", choices=["local", "transformer-engine"], default="local")
    p.add_argument("--accumulation", type=int)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--sync-steps", type=int, default=1)
    p.add_argument("--sequence", type=int, default=128)
    args = p.parse_args()
    if args.sync_steps < 1 or args.steps < args.sync_steps or args.steps % args.sync_steps:
        p.error("steps must be a positive multiple of sync-steps")
    if not args.tiny and (args.model is None or args.data is None):
        p.error("official run requires --model and --data; --tiny is synthetic only")
    if args.tiny and args.pp > 4:
        p.error("tiny fixture has 4 layers: use --pp 1/2/4")
    if args.etp is None:
        args.etp = args.tp
    tp, pp, dp, ep, cp = parallel_sizes(vars(args))
    etp = expert_tensor_size(vars(args))
    root = args.output.resolve()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "di_ps.distributed",
            "init",
            "--output",
            str(root),
            "--workers",
            "1",
            "--attention-backend",
            args.attention_backend,
            "--tp",
            str(tp),
            "--pp",
            str(pp),
            "--dp",
            str(dp),
            "--ep",
            str(ep),
            "--cp",
            str(cp),
            "--etp",
            str(etp),
            "--moe-expert-backend",
            args.moe_expert_backend,
            "--moe-token-dispatcher",
            args.moe_token_dispatcher,
        ],
        check=True,
    )
    data = root / "data"
    data.mkdir()
    if args.tiny:
        from tiny_model import source

        args.model = source(root / "model")
        args.sequence = 8
        np.savez(
            data / "train.npz",
            tokens=np.random.default_rng(91).integers(0, 32, (32, 9), dtype=np.int32),
            masks=np.ones((32, 8), dtype=np.float32),
        )
    else:
        from di_ps.weights.local_hf import open_runtime_weights

        local = open_runtime_weights(args.model)
        if local.config["model_type"] != "qwen3_moe":
            raise ValueError("this demo requires official Qwen3 MoE weights")
        with np.load(args.data / "train.npz", allow_pickle=False) as original:
            if original["tokens"].shape[1] < args.sequence + 1:
                raise ValueError("prepared WikiText sequence is too short")
            np.savez(
                data / "train.npz",
                tokens=original["tokens"][:32, : args.sequence + 1],
                masks=original["masks"][:32, : args.sequence],
            )
    master = read_json(root / "master.json")
    mp, sp = free_port(), free_port()
    master.update(listen=f"127.0.0.1:{mp}", steps=args.steps, stepsPerSync=args.sync_steps)
    master["workers"][0].update(
        sequenceLength=args.sequence,
        microBatchSize=1,
        gradientAccumulationSteps=args.accumulation or max(2, pp),
        allowTF32=True,
        activationRecomputeLayers=1,
    )
    atomic_json(root / "master.json", master)
    for role in ("admin", "ps0", "worker1"):
        cfg = read_json(root / f"{role}.json")
        cfg["master"] = f"127.0.0.1:{mp}"
        if role == "ps0":
            cfg.update(
                listen=f"127.0.0.1:{sp}",
                advertise=f"127.0.0.1:{sp}",
                modelDirectory=str(args.model.resolve()),
                sourceLoadWorkers=16,
            )
        if role == "worker1":
            cfg.update(datasetDirectory=str(data))
        atomic_json(root / f"{role}.json", cfg)
    if args.prepare_only:
        atomic_json(
            root / "demo-status.json",
            dict(
                status="PREPARED_NOT_STARTED",
                synthetic=args.tiny,
                tp=tp,
                pp=pp,
                dp=dp,
                ep=ep,
                cp=cp,
                steps=args.steps,
            ),
        )
        print("Prepared; start with: di-ps-distribute launch --plan", root / "launch.json")
        return
    atomic_json(root / "demo-status.json", dict(status="RUNNING", synthetic=args.tiny))
    with (root / "launcher.log").open("w") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "di_ps.distributed",
                "launch",
                "--plan",
                str(root / "launch.json"),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    state = read_json(root / "state/master.json")
    assert state["status"] == "SUCCEEDED" and not state["unconfirmedCleanup"]
    ranks = [
        read_json(root / f"runs/worker1/training/rank-{i}.json")
        for i in range(world_size(vars(args)))
    ]
    assert all(
        r["localStep"] == args.steps and r["completedVersion"] == args.steps // args.sync_steps
        for r in ranks
    )
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    scalars = (
        EventAccumulator(str(root / "runs/worker1/training/tensorboard"))
        .Reload()
        .Scalars("train/loss")
    )
    assert [s.step for s in scalars] == list(range(1, args.steps + 1))
    events = EventAccumulator(str(root / "runs/worker1/training/tensorboard")).Reload()
    losses = {}
    for tag in ("train/loss", "train/router_aux_loss", "train/total_loss"):
        values = events.Scalars(tag)
        assert [s.step for s in values] == list(range(1, args.steps + 1)), tag
        assert all(math.isfinite(s.value) for s in values), tag
        losses[tag] = [s.value for s in values]
    np.testing.assert_allclose(
        losses["train/total_loss"],
        np.array(losses["train/loss"]) + np.array(losses["train/router_aux_loss"]),
        rtol=1e-6,
        atol=1e-6,
    )
    for rank in ranks:
        assert [s["baseVersion"] for s in rank["steps"]] == [
            i // args.sync_steps for i in range(args.steps)
        ]
    ps = read_json(root / "runs/ps0/result.json")
    assert len(ps["aggregations"]) == args.steps // args.sync_steps and not ps["failure"]
    assert all(set(x["contributionTokens"]) == {"worker1"} for x in ps["aggregations"])
    result = dict(
        status="PASSED",
        synthetic=args.tiny,
        modelType="qwen3_moe",
        tp=tp,
        pp=pp,
        dp=dp,
        ep=ep,
        cp=cp,
        etp=etp,
        moeExpertBackend=args.moe_expert_backend,
        moeTokenDispatcher=args.moe_token_dispatcher,
        attentionBackend=args.attention_backend,
        steps=args.steps,
        stepsPerSync=args.sync_steps,
        auxiliaryLosses=losses["train/router_aux_loss"],
        totalLosses=losses["train/total_loss"],
        sequenceLength=args.sequence,
        source=str(args.model),
        losses=[s.value for s in scalars],
        globalVersion=ps["version"],
        checkpointSaved=False,
        allRanksComplete=True,
        cleanupConfirmed=True,
        peakAllocatedGiB=max(r["maxCudaAllocatedBytes"] for r in ranks) / 2**30,
        psAggregations=ps["aggregations"],
    )
    atomic_json(root / "summary.json", result)
    atomic_json(root / "demo-status.json", dict(status="PASSED", synthetic=args.tiny))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        if "--output" in sys.argv:
            output = Path(sys.argv[sys.argv.index("--output") + 1])
            if output.is_dir():
                atomic_json(output / "demo-status.json", dict(status="FAILED", error=str(exc)))
        raise
