"""Single-job coordinator: membership, leases, cancellation and cleanup acknowledgments.

Optional durable checkpoints use PostgreSQL; JSON remains an audit record.
"""

import copy
import hashlib
import hmac
import math
import secrets
import signal
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from di_ps.distributed.common import (
    TERMINAL,
    atomic_json,
    digest,
    local_path,
    positive,
    read_json,
    secret,
)
from di_ps.distributed.rpc import Server
from di_ps.models.attention import attention_policy
from di_ps.models.moe import moe_policy
from di_ps.models.runtime import architecture
from di_ps.training.parallel_layout import expert_tensor_size, parallel_sizes, topology, world_size


class Coordinator:
    def __init__(
        self,
        config: dict[str, Any],
        tokens: dict[str, str],
        output: Path,
        *,
        clock: Any = time.monotonic,
        durability: Any = None,
    ) -> None:
        self.config, self.tokens, self.output, self.clock = config, tokens, output, clock
        self.run_id = config.get("_runId") or uuid.uuid4().hex
        self.durability = durability
        self.data_secret = secrets.token_bytes(32)
        self.data_tokens: dict[str, str] = {}
        self.lock = threading.RLock()
        if not isinstance(config.get("jobId"), str) or not config["jobId"]:
            raise ValueError("jobId must be a nonempty string")
        if not isinstance(config.get("workers"), list) or not 1 <= len(config["workers"]) <= 8:
            raise ValueError("this profile supports 1..8 fixed Workers")
        self.workers = {w["id"]: w for w in config["workers"]}
        if not self.workers or len(self.workers) != len(config["workers"]):
            raise ValueError("workers must have unique ids")
        if not all(isinstance(k, str) and k and ":" not in k for k in self.workers):
            raise ValueError("invalid Worker id")
        for key in (
            "steps",
            "stepsPerSync",
            "leaseSeconds",
            "joinTimeoutSeconds",
            "stopGraceSeconds",
        ):
            positive(config[key], key)
        if config["parameterDtype"] not in ("BFLOAT16", "FLOAT32"):
            raise ValueError("invalid parameter dtype")
        for worker in self.workers.values():
            attention_policy(worker.get("attentionBackend", "local"))
            moe_policy(worker)
            tp, pp, dp = topology(worker)
            if worker.get("backend") == "protocol-probe" and (
                parallel_sizes(worker)[1:] != (1, 1, 1, 1)
                or expert_tensor_size(worker) != tp
                or moe_policy(worker) != moe_policy({})
            ):
                raise ValueError("protocol-probe supports TP only")
            for key in ("microBatchSize", "gradientAccumulationSteps", "sequenceLength"):
                positive(worker[key], key)
            lr = worker.get("learningRate", 1e-5)
            if type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0:
                raise ValueError("learningRate must be finite and positive")
            if worker.get("backend", "megatron") not in ("megatron", "protocol-probe"):
                raise ValueError("unknown Worker backend")
            for flag in ("allowTF32", "tensorboard"):
                if flag in worker and type(worker[flag]) is not bool:
                    raise ValueError(flag + " must be boolean")
            if (
                type(worker.get("activationRecomputeLayers", 0)) is not int
                or worker.get("activationRecomputeLayers", 0) < 0
            ):
                raise ValueError("invalid activation recomputation count")
            if (
                type(worker.get("seed", 20260923)) is not int
                or not 0 <= worker.get("seed", 20260923) < 2**31
            ):
                raise ValueError("invalid seed")
        expected = {"admin", "ps:ps0"} | {"worker:" + name for name in self.workers}
        if set(tokens) != expected:
            raise ValueError("credentials must exactly match admin, ps0 and expected Workers")
        self.expected = expected - {"admin"}
        self.nodes: dict[str, dict[str, Any]] = {}
        self.status, self.reason = "WAITING", ""
        self.target: str | None = None
        self.started = self.clock()
        self.stop_started: float | None = None
        self.ps_info: dict[str, Any] | None = None
        self.finished: set[str] = set()
        self.version = durability.resume["version"] if durability and durability.resume else 0
        self.events: list[dict[str, Any]] = []
        self._persist()

    def _persist(self) -> None:
        atomic_json(self.output, self.snapshot())
        self._saved_at = self.clock()

    def snapshot(self) -> dict[str, Any]:
        return {
            "jobId": self.config["jobId"],
            "runId": self.run_id,
            "status": self.status,
            "reason": self.reason,
            "targetStatus": self.target,
            "version": self.version,
            "formalMetadataCommit": bool(self.durability and self.durability.latest),
            "durableStep": self.durability.latest["step"]
            if self.durability and self.durability.latest
            else None,
            "snapshotUnixTime": time.time(),
            "nodes": {
                k: {f: v for f, v in n.items() if f not in ("info",)} for k, n in self.nodes.items()
            },
            "finishedWorkers": sorted(self.finished),
            "unconfirmedCleanup": sorted(k for k, n in self.nodes.items() if not n["exited"]),
            "events": self.events,
        }

    def stop(self, target: str, reason: str) -> None:
        with self.lock:
            if self.status in TERMINAL:
                return
            if self.status != "STOPPING":
                self.status, self.target = "STOPPING", target
                self.reason, self.stop_started = reason, self.clock()
                self.events.append({"event": "stop-requested", "target": target, "reason": reason})
            elif target == "FAILED" and self.target == "SUCCEEDED":
                self.target, self.reason = target, reason
            self._persist()

    def tick(self) -> None:
        with self.lock:
            now = self.clock()
            if self.durability and self.status not in TERMINAL:
                self.durability.renew()
            if now - self._saved_at >= 3:
                self._persist()
            if self.status == "WAITING" and now - self.started > self.config["joinTimeoutSeconds"]:
                self.stop("FAILED", "registration timeout")
            if self.status in ("WAITING", "RUNNING"):
                for name, node in self.nodes.items():
                    if (
                        not node["exited"]
                        and now - node["lastHeartbeat"] > self.config["leaseSeconds"]
                    ):
                        self.stop("FAILED", "heartbeat expired: " + name)
                        break
            if self.status == "STOPPING":
                clean = all(n["exited"] for n in self.nodes.values())
                expired = (
                    self.stop_started is not None
                    and now - self.stop_started >= self.config["stopGraceSeconds"]
                )
                if clean or expired:
                    self.status = self.target or "FAILED"
                    if self.status == "SUCCEEDED" and not clean:
                        self.status, self.reason = "FAILED", "cleanup acknowledgment timeout"
                    self._persist()

    def _response(self, principal: str) -> dict[str, Any]:
        value: dict[str, Any] = {
            "status": self.status,
            "jobId": self.config["jobId"],
            "runId": self.run_id,
            "reason": self.reason,
            "version": self.version,
            "leaseSeconds": self.config["leaseSeconds"],
            "targetStatus": self.target,
        }
        if self.durability:
            value.update(self.durability.response(principal))
        if principal == "ps:ps0":
            value["membersReady"] = self.expected <= self.nodes.keys()
            value["psPlan"] = {
                "workers": [
                    dict(
                        w,
                        token=self.data_tokens.get(name),
                        instanceId=self.nodes.get("worker:" + name, {}).get("instanceId"),
                    )
                    for name, w in self.workers.items()
                ],
                "parameterDtype": self.config["parameterDtype"],
                "stepsPerSync": self.config["stepsPerSync"],
            }
        if principal.startswith("worker:") and self.status == "RUNNING":
            assert self.ps_info is not None
            name = principal.split(":", 1)[1]
            worker = self.workers[name]
            value["assignment"] = {
                "jobId": self.config["jobId"],
                "runId": self.run_id,
                "workerId": name,
                "ps": self.ps_info["endpoint"],
                "config": self.ps_info["config"],
                "tensors": self.ps_info["tensors"],
                "identity": self.ps_info["identity"],
                "tp": worker["tensorParallelSize"],
                "pp": worker.get("pipelineParallelSize", 1),
                "dp": worker.get("dataParallelSize", 1),
                "ep": worker.get("expertParallelSize", 1),
                "etp": expert_tensor_size(worker),
                "cp": worker.get("contextParallelSize", 1),
                "stepsToRun": self.config["steps"],
                "stepsPerSync": self.config["stepsPerSync"],
                "parameterDtype": self.config["parameterDtype"],
                "workerIndex": list(self.workers).index(name),
                "workerCount": len(self.workers),
                "instanceId": self.nodes[principal]["instanceId"],
                "token": self.data_tokens[name],
                "training": worker,
            }
        return value

    def dispatch(self, principal: str, action: str, body: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if principal == "admin":
                if action == "status":
                    return copy.deepcopy(self.snapshot())
                if action == "cancel":
                    self.stop("CANCELLED", str(body.get("reason", "user requested stop"))[:512])
                    return self.snapshot()
                raise PermissionError("admin operation not allowed")
            if principal not in self.expected:
                raise PermissionError("node is not enrolled")
            if action == "register":
                instance = body.get("instanceId")
                if not isinstance(instance, str) or len(instance) < 16:
                    raise ValueError("invalid process instance id")
                info = body.get("info", {})
                if not isinstance(info, dict):
                    raise ValueError("invalid registration metadata")
                if principal.startswith("worker:"):
                    expected_worker = self.workers[principal.split(":", 1)[1]]
                    if parallel_sizes(info) != parallel_sizes(
                        expected_worker
                    ) or expert_tensor_size(info) != expert_tensor_size(expected_worker):
                        raise ValueError(
                            "Worker registration TP/PP/DP/EP/CP/ETP differs from job configuration"
                        )
                    if info.get("worldSize", world_size(info)) != world_size(expected_worker):
                        raise ValueError("Worker registration GPU count differs from job")
                if not isinstance(info, dict):
                    raise ValueError("invalid registration metadata")
                existing = self.nodes.get(principal)
                if existing:
                    if existing["instanceId"] != instance or existing["info"] != info:
                        raise RuntimeError("node already registered; replacement needs a new job")
                elif self.status == "WAITING":
                    self.nodes[principal] = dict(
                        instanceId=instance,
                        info=copy.deepcopy(info),
                        lastHeartbeat=self.clock(),
                        exited=False,
                        phase="REGISTERED",
                    )
                    if principal.startswith("worker:"):
                        self.data_tokens[principal.split(":", 1)[1]] = hmac.new(
                            self.data_secret,
                            (self.run_id + principal + instance).encode(),
                            hashlib.sha256,
                        ).hexdigest()
                    self.events.append({"event": "registered", "node": principal})
                self._persist()
                return self._response(principal)
            node = self.nodes.get(principal)
            if node is None or body.get("instanceId") != node["instanceId"]:
                raise RuntimeError("unregistered or superseded node instance")
            node["lastHeartbeat"] = self.clock()
            if action == "checkpoint":
                if not self.durability:
                    raise ValueError("database checkpointing is not enabled")
                self.durability.prepare(self, principal, body["receipt"])
                return self._response(principal)
            if action == "heartbeat":
                node["phase"] = str(body.get("phase", "ALIVE"))[:64]
                if principal == "ps:ps0":
                    reported = body.get("version", self.version)
                    if (
                        type(reported) is not int
                        or not 0 <= reported <= self.config["steps"] // self.config["stepsPerSync"]
                    ):
                        raise ValueError("invalid PS progress")
                    self.version = max(
                        self.version, reported
                    )  # concurrent heartbeat responses may arrive out of order
                if body.get("failure"):
                    self.stop("FAILED", principal + ": " + str(body["failure"])[:512])
                return self._response(principal)
            if action == "ready" and principal == "ps:ps0":
                if self.ps_info is not None:
                    if self.ps_info != body["model"]:
                        raise RuntimeError("PS initialization metadata changed")
                else:
                    model = body["model"]
                    if set(model) != {"config", "tensors", "identity", "endpoint"}:
                        raise ValueError("invalid PS model descriptor")
                    if model["identity"] != digest(
                        {"config": model["config"], "tensors": model["tensors"]}
                    ):
                        raise ValueError("model descriptor digest differs")
                    for w in self.workers.values():
                        tp, pp, _ = topology(w)
                        architecture(model["config"]).validate_topology(model["config"], w)
                        layers = model["config"]["num_hidden_layers"]
                        recompute = w.get("activationRecomputeLayers", 0)
                        if recompute and (layers // pp) % recompute:
                            raise ValueError("recomputation must divide the model layer count")
                    if self.durability and self.durability.resume:
                        saved = self.durability.resume["receipts"]["ps:ps0"]["model"]
                        if saved != {k: model[k] for k in saved}:
                            raise ValueError("restored PS model differs from committed descriptor")
                    self.ps_info = copy.deepcopy(model)
                self._maybe_start()
                self._persist()
                return self._response(principal)
            if action == "finished" and principal.startswith("worker:"):
                worker = self.workers[principal.split(":", 1)[1]]
                if (
                    (
                        self.durability
                        and (
                            not self.durability.latest
                            or self.durability.latest["step"] != self.config["steps"]
                        )
                    )
                    or body.get("localStep") != self.config["steps"]
                    or body.get("version") != self.config["steps"] // self.config["stepsPerSync"]
                ):
                    self.stop("FAILED", principal + " completion progress mismatch")
                elif self.status == "RUNNING":
                    self.finished.add(principal)
                    node["phase"] = "FINISHED"
                    node["localStep"] = body["localStep"]
                    node["microBatchSize"] = worker["microBatchSize"]
                    if len(self.finished) == len(self.workers):
                        self.stop("SUCCEEDED", "all Workers completed requested steps")
                self._persist()
                return self._response(principal)
            if action == "exited":
                node["exited"], node["phase"] = True, "EXITED"
                node["exitReason"] = str(body.get("reason", ""))[:512]
                if self.status in ("WAITING", "RUNNING") and principal not in self.finished:
                    self.stop("FAILED", principal + " exited before completion")
                self.tick()
                self._persist()
                return self._response(principal)
            raise PermissionError("operation not allowed for node")

    def _maybe_start(self) -> None:
        if (
            self.status == "WAITING"
            and self.ps_info is not None
            and set(self.nodes) == self.expected
        ):
            self.status = "RUNNING"
            self.events.append({"event": "running", "workers": len(self.workers)})


def run(config_path: Path, *, run_id: str | None = None) -> int:
    config = read_json(config_path)
    config["_runId"] = run_id or uuid.uuid4().hex
    output = local_path(config_path, config["stateFile"])
    if output.exists():
        raise FileExistsError("state exists: use a new job/output; implicit restart is unsupported")
    tokens = {k: secret(local_path(config_path, p)) for k, p in config["credentials"].items()}

    # Registration can arrive after PS initialization.
    def dispatch(principal: str, action: str, body: dict[str, Any]) -> dict[str, Any]:
        result = state.dispatch(principal, action, body)
        with state.lock:
            state._maybe_start()
            if action == "register":
                state._persist()
            if state.status == "RUNNING" and result.get("status") == "WAITING":
                result = state._response(principal)
        return result

    tls = config.get("tls", {})
    server = Server(
        config["listen"],
        tokens,
        dispatch,
        run_id=config["_runId"],
        certificate=local_path(config_path, tls["certificateFile"]).read_bytes() if tls else None,
        private_key=local_path(config_path, tls["privateKeyFile"]).read_bytes() if tls else None,
    )
    durability = None
    try:
        if "checkpoint" in config:
            from di_ps.distributed.durability import Durability

            durability = Durability(config_path, config)
        elif config.get("resume"):
            raise ValueError("resume requires configured database checkpointing")
        state = Coordinator(config, tokens, output, durability=durability)
        atomic_json(
            local_path(config_path, config.get("sessionFile", "runtime-session.json")),
            {"jobId": config["jobId"], "runId": state.run_id},
        )
    except BaseException:
        if durability is not None:
            durability.close()
        server.close()
        raise
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: state.stop("CANCELLED", "Master received stop signal"))
    server.start()
    print("Master listening", config["listen"], flush=True)
    try:
        while state.status not in TERMINAL:
            try:
                state.tick()
            except Exception as exc:
                state.stop("FAILED", "database authority unavailable: " + type(exc).__name__)
            time.sleep(0.2)
        print(state.status, state.reason, flush=True)
        # Brief query window; authoritative final audit is the state file.
        time.sleep(1)
        return 0 if state.status in ("SUCCEEDED", "CANCELLED") else 1
    finally:
        server.close()
        if durability is not None:
            durability.close()
