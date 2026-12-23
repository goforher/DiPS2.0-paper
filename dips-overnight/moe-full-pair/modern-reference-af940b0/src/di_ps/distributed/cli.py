"""Independent Master/PS/Worker launch and job control CLI."""

import argparse
import json
import os
import secrets
import sys
import time
import uuid
from pathlib import Path

from di_ps.distributed.common import TERMINAL, atomic_json, read_json
from di_ps.training.parallel_layout import parallel_sizes


def init(args: argparse.Namespace) -> int:
    root = args.output.resolve()
    if args.workers < 1 or args.workers > 8 or args.tp not in (1, 2, 4, 8):
        raise ValueError("supports 1..8 Workers, each TP1/2/4/8")
    tp, pp, dp, ep, cp = parallel_sizes(
        dict(
            tp=args.tp,
            etp=getattr(args, "etp", None) or args.tp,
            pp=getattr(args, "pp", 1),
            dp=getattr(args, "dp", 1),
            ep=getattr(args, "ep", 1),
            cp=getattr(args, "cp", 1),
        )
    )
    size = tp * pp * dp * cp
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    workers = [
        dict(
            id=f"worker{i + 1}",
            tensorParallelSize=tp,
            pipelineParallelSize=pp,
            dataParallelSize=dp,
            expertParallelSize=ep,
            expertTensorParallelSize=getattr(args, "etp", None) or tp,
            contextParallelSize=cp,
            attentionBackend=getattr(args, "attention_backend", "local"),
            moeExpertBackend=getattr(args, "moe_expert_backend", "sequential"),
            moeTokenDispatcher=getattr(args, "moe_token_dispatcher", "allgather"),
            microBatchSize=1,
            gradientAccumulationSteps=1,
            sequenceLength=2048,
            learningRate=1e-5,
            activationRecomputeLayers=1,
            allowTF32=True,
            tensorboard=True,
            seed=20260923,
        )
        for i in range(args.workers)
    ]
    credentials = {"admin": "admin.token", "ps:ps0": "ps0.token"}
    credentials.update({"worker:" + w["id"]: w["id"] + ".token" for w in workers})
    for filename in credentials.values():
        fd = os.open(root / filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as stream:
            stream.write(secrets.token_hex(32) + "\n")
    master_address, ps_address = args.master_host + ":51000", args.ps_host + ":52000"
    job_id = uuid.uuid4().hex
    atomic_json(
        root / "master.json",
        dict(
            jobId=job_id,
            listen="0.0.0.0:51000",
            stateFile="state/master.json",
            credentials=credentials,
            workers=workers,
            steps=500,
            stepsPerSync=64,
            parameterDtype="BFLOAT16",
            leaseSeconds=15,
            joinTimeoutSeconds=3600,
            stopGraceSeconds=45,
        ),
    )
    atomic_json(
        root / "admin.json",
        dict(master=master_address, tokenFile="admin.token", sessionFile="runtime-session.json"),
    )
    ps = dict(
        master=master_address,
        tokenFile="ps0.token",
        sessionFile="runtime-session.json",
        listen="0.0.0.0:52000",
        advertise=ps_address,
        modelDirectory=args.model_directory,
        output="runs/ps0",
        memoryBudgetBytes=512 << 30,
        ioTimeoutSeconds=1800,
    )
    if args.checkpoint:
        ps["initialCheckpoint"] = dict(
            paths=[args.checkpoint], layout="megatron", maxBytes=256 << 30
        )
    atomic_json(root / "ps0.json", ps)
    nodes = [
        dict(
            name="master",
            role="master",
            host="local",
            cwd=str(root),
            commandPrefix=[sys.executable],
            config="master.json",
        ),
        dict(
            name="ps0",
            role="ps",
            host="local",
            cwd=str(root),
            commandPrefix=[sys.executable],
            config="ps0.json",
        ),
    ]
    for index, worker in enumerate(workers):
        name = worker["id"]
        atomic_json(
            root / (name + ".json"),
            dict(
                master=master_address,
                tokenFile=name + ".token",
                sessionFile="runtime-session.json",
                gpuDevices=list(range(index * size, (index + 1) * size)),
                tensorParallelSize=tp,
                pipelineParallelSize=pp,
                dataParallelSize=dp,
                expertParallelSize=ep,
                expertTensorParallelSize=getattr(args, "etp", None) or tp,
                contextParallelSize=cp,
                datasetDirectory=args.dataset_directory,
                output="runs/" + name,
                requireIdleGpu=True,
                ioTimeoutSeconds=1800,
                timeoutSeconds=43200,
            ),
        )
        nodes.append(
            dict(
                name=name,
                role="worker",
                host="local",
                cwd=str(root),
                commandPrefix=[sys.executable],
                config=name + ".json",
            )
        )
    atomic_json(
        root / "launch.json",
        dict(adminConfig="admin.json", output="launch-logs", nodes=nodes, cleanupTimeoutSeconds=60),
    )
    if args.database_dsn_file:
        from di_ps.distributed.common import read_dsn

        dsn = read_dsn(args.database_dsn_file.resolve())
        fd = os.open(root / "database.dsn", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as stream:
            stream.write(dsn + "\n")
        master = read_json(root / "master.json")
        master.update(
            database=dict(dsnFile="database.dsn", schema=args.database_schema, leaseSeconds=30),
            checkpoint=dict(everySyncRounds=args.checkpoint_every_syncs, timeoutSeconds=7200),
        )
        atomic_json(root / "master.json", master)
    print(
        "Created", root, "\nEdit addresses/assets/GPU allocation before launch. Tokens are private."
    )
    return 0


def main() -> int:
    if os.environ.get("DI_PS_DEBUG_STACK_TIMEOUT"):
        import faulthandler

        faulthandler.dump_traceback_later(int(os.environ["DI_PS_DEBUG_STACK_TIMEOUT"]), repeat=True)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("master", "ps", "worker"):
        role = commands.add_parser(name)
        role.add_argument("--config", type=Path, required=True)
        role.add_argument("--run-id", help="Fresh launch identity; normally supplied by launcher")
    create = commands.add_parser("init", help="Create a fresh private job configuration")
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--workers", type=int, default=2)
    create.add_argument("--tp", type=int, default=4)
    create.add_argument("--pp", type=int, default=1)
    create.add_argument("--dp", type=int, default=1)
    create.add_argument("--master-host", default="127.0.0.1")
    create.add_argument("--ps-host", default="127.0.0.1")
    create.add_argument("--model-directory", default="/assets/qwen3-8b")
    create.add_argument("--dataset-directory", default="/assets/wikitext/data-seq2048")
    create.add_argument(
        "--ep", type=int, default=1, help="ETP*EP divides TP*DP*CP; not an extra GPU multiplier"
    )
    create.add_argument("--cp", type=int, default=1)
    create.add_argument(
        "--etp", type=int, choices=(1, 2, 4, 8), default=None, help="expert TP; defaults to TP"
    )
    create.add_argument(
        "--moe-expert-backend", choices=("sequential", "grouped-gemm"), default="sequential"
    )
    create.add_argument(
        "--moe-token-dispatcher", choices=("allgather", "alltoall"), default="allgather"
    )
    create.add_argument(
        "--attention-backend", choices=("local", "transformer-engine"), default="local"
    )
    create.add_argument("--checkpoint")
    create.add_argument("--database-dsn-file", type=Path)
    create.add_argument("--database-schema", default="public")
    create.add_argument("--checkpoint-every-syncs", type=int, default=1)
    migration = commands.add_parser(
        "db-migrate", help="Apply checksum-locked PostgreSQL migrations"
    )
    migration.add_argument("--dsn-file", type=Path, required=True)
    migration.add_argument("--schema", default="public")
    migration.add_argument("--directory", type=Path, default=Path("migrations"))
    resume = commands.add_parser(
        "resume", help="Prepare fresh role outputs; restore only a DB-committed generation"
    )
    resume.add_argument("--job", type=Path, required=True)
    resume.add_argument("--steps", type=int)
    resume.add_argument("--launch", action="store_true")
    status = commands.add_parser("status")
    status.add_argument("--session-file", type=Path)
    selection = status.add_mutually_exclusive_group(required=True)
    selection.add_argument("--config", type=Path)
    selection.add_argument("--state-file", type=Path)
    cancel = commands.add_parser("cancel")
    cancel.add_argument("--session-file", type=Path)
    cancel.add_argument("--config", type=Path, required=True)
    cancel.add_argument("--reason", default="user requested stop")
    cancel.add_argument("--wait-seconds", type=int, default=60)
    launch = commands.add_parser("launch")
    launch.add_argument("--plan", type=Path, required=True)
    launch.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.command == "cancel" and args.wait_seconds < 0:
        parser.error("--wait-seconds must be nonnegative")
    if getattr(args, "run_id", None):
        try:
            if uuid.UUID(hex=args.run_id).hex != args.run_id:
                raise ValueError()
        except ValueError:
            parser.error("--run-id must be a 32-character UUID hex value")
    if args.command == "db-migrate":
        from di_ps.distributed.common import read_dsn
        from di_ps.metadata.migrations import migrate

        files = sorted(args.directory.glob("*.sql"))
        if not files:
            raise FileNotFoundError("no SQL migrations found")
        for migration in files:
            migrate(read_dsn(args.dsn_file), migration, schema=args.schema)
        print("Database migrations applied")
        return 0
    if args.command == "resume":
        from di_ps.distributed.resume import prepare_resume

        plan = prepare_resume(args.job.resolve(), args.steps)
        if args.launch:
            from di_ps.distributed.launch import run

            return run(plan)
        print("Prepared resume; launch --plan", plan)
        return 0
    if args.command == "init":
        return init(args)
    if args.command == "master":
        from di_ps.distributed.master import run

        return run(args.config, run_id=args.run_id)
    if args.command == "ps":
        from di_ps.distributed.ps import run

        return run(args.config, run_id=args.run_id)
    if args.command == "worker":
        from di_ps.distributed.worker import run

        return run(args.config, run_id=args.run_id)
    if args.command == "launch":
        from di_ps.distributed.launch import run

        return run(args.plan, dry_run=args.dry_run)
    if args.command == "status" and args.state_file:
        print(
            json.dumps(
                dict(
                    read_json(args.state_file),
                    observedOffline=True,
                    note="Last persisted audit; not proof of a live Master",
                ),
                indent=2,
            )
        )
        return 0
    from di_ps.distributed.rpc import client_from_config

    control_config = read_json(args.config)
    if args.session_file:
        control_config["sessionFile"] = str(args.session_file.resolve())
    client = client_from_config(args.config, control_config)
    try:
        result = client.request(
            "cancel" if args.command == "cancel" else "status",
            {"reason": args.reason} if args.command == "cancel" else {},
        )
        if args.command == "cancel" and args.wait_seconds:
            deadline = time.monotonic() + args.wait_seconds
            while result["status"] not in TERMINAL and time.monotonic() < deadline:
                time.sleep(0.2)
                result = client.request("status")
        print(json.dumps(result, indent=2))
        return (
            2
            if args.command == "cancel"
            and args.wait_seconds > 0
            and result["status"] not in TERMINAL
            else 0
        )
    finally:
        client.close()
