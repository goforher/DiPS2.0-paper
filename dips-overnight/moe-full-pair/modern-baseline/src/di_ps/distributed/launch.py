"""One submission entry for local or SSH process launch; roles are unchanged."""

import shlex
import signal
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import grpc

from di_ps.distributed.common import atomic_json, local_path, read_json, terminate_group
from di_ps.distributed.rpc import client_from_config


def command(node: dict[str, Any], run_id: str | None = None) -> tuple[list[str], str | None]:
    if node["role"] not in ("master", "ps", "worker"):
        raise ValueError("unknown deployment role")
    prefix = node["commandPrefix"]
    if (
        not isinstance(prefix, list)
        or not prefix
        or any(not isinstance(x, str) or not x for x in prefix)
    ):
        raise ValueError("commandPrefix must be a nonempty argv list")
    argv = [*prefix, "-m", "di_ps.distributed", node["role"], "--config", node["config"]]
    if run_id:
        argv += ["--run-id", run_id]
    if node["host"] == "local":
        return argv, node["cwd"]
    if (
        not isinstance(node["host"], str)
        or node["host"].startswith("-")
        or any(c.isspace() for c in node["host"])
    ):
        raise ValueError("invalid SSH host alias")
    remote = "cd " + shlex.quote(node["cwd"]) + " && exec " + shlex.join(argv)
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", node["host"], remote], None


def run(path: Path, *, dry_run: bool = False) -> int:
    config = read_json(path)
    nodes = config["nodes"]
    if sum(n["role"] == "master" for n in nodes) != 1 or sum(n["role"] == "ps" for n in nodes) != 1:
        raise ValueError("launch plan requires one Master and one PS")
    if not any(n["role"] == "worker" for n in nodes) or len({n["name"] for n in nodes}) != len(
        nodes
    ):
        raise ValueError("plan requires Workers and unique node names")
    if any(not n["name"].replace("-", "").replace("_", "").isalnum() for n in nodes):
        raise ValueError("node name must be a simple filename")
    ordered = sorted(nodes, key=lambda n: n["role"] != "master")
    run_id = uuid.uuid4().hex
    commands = [
        dict(name=n["name"], argv=command(n, run_id)[0], cwd=command(n, run_id)[1]) for n in ordered
    ]
    if dry_run:
        import json

        print(json.dumps(commands, indent=2))
        return 0
    admin_path = local_path(path, config["adminConfig"])
    client = client_from_config(admin_path, {**read_json(admin_path), "_runId": run_id})
    output = local_path(path, config["output"])
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output / "commands.json", commands)
    children: list[subprocess.Popen[Any]] = []
    streams: list[Any] = []
    code, reason = 1, ""
    owned = False
    previous_term = signal.getsignal(signal.SIGTERM)

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        for entry in commands:
            log = (output / (entry["name"] + ".log")).open("w")
            streams.append(log)
            child = subprocess.Popen(
                entry["argv"],
                cwd=entry["cwd"],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            children.append(child)
            if len(children) == 1:
                deadline = time.monotonic() + config.get("startupTimeoutSeconds", 120)
                while True:
                    if child.poll() is not None:
                        raise RuntimeError("Master launcher exited; see logs")
                    try:
                        state = client.request("status", timeout=2)
                        if state["status"] != "WAITING":
                            raise RuntimeError("Master endpoint is not a fresh waiting job")
                        owned = True
                        atomic_json(
                            output / "runtime-session.json",
                            {"jobId": state["jobId"], "runId": run_id},
                        )
                        break
                    except grpc.RpcError as exc:
                        if exc.code() not in (
                            grpc.StatusCode.UNAVAILABLE,
                            grpc.StatusCode.DEADLINE_EXCEEDED,
                        ):
                            raise RuntimeError("Master endpoint belongs to another run") from exc
                        if time.monotonic() > deadline:
                            raise TimeoutError("Master startup timed out") from exc
                        time.sleep(0.2)
        while True:
            codes = [child.poll() for child in children]
            if any(value is not None and value != 0 for value in codes):
                raise RuntimeError("role process failed; inspect per-node logs")
            if all(value == 0 for value in codes):
                code = 0
                break
            time.sleep(0.2)
    except KeyboardInterrupt:
        reason, code = "launcher interrupted by user", 130
    except Exception as exc:
        reason = str(exc)
        print("Launch error:", reason, flush=True)
    finally:
        if code:
            try:
                if owned:
                    client.request("cancel", {"reason": reason or "launcher failed"}, timeout=5)
            except grpc.RpcError:
                pass
            deadline = time.monotonic() + config.get("cleanupTimeoutSeconds", 60)
            while owned and any(c.poll() is None for c in children) and time.monotonic() < deadline:
                time.sleep(0.2)
        for child in children:
            if child.poll() is None:
                terminate_group(child, grace=2)
        for log in streams:
            log.close()
        client.close()
        signal.signal(signal.SIGTERM, previous_term)
        atomic_json(
            output / "result.json",
            {
                "exitCode": code,
                "runId": run_id,
                "masterOwnershipConfirmed": owned,
                "reason": reason,
                "nodes": [
                    {"name": entry["name"], "exitCode": child.poll()}
                    for entry, child in zip(commands, children, strict=False)
                ],
                "remoteCleanupRequiresMasterOrNodeLease": True,
            },
        )
    return code
