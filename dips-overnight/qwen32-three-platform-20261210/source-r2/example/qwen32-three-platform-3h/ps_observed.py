"""Timestamp stock bd4c787 all-Worker PS events. Read no payload or credentials."""
import inspect
import json
import os
import sys
import textwrap
import threading
import time

from di_ps.distributed import ps as ps_module
from qwen32_snapshot import capture

PS = ps_module.DistributedPS
log_path = os.environ["LAYOUT_EVENTS"]
run_id = os.environ["LAYOUT_RUN_ID"]
lock = threading.Lock()
fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o644)


def event(kind, **fields):
    with lock:
        point = {"event": kind, "label": run_id, "monoNs": time.monotonic_ns(),
                 "unixNs": time.time_ns(), **fields}
        data = (json.dumps(point, separators=(",", ":")) + "\n").encode()
        if os.write(fd, data) != len(data):
            raise OSError("partial PS event write")


def context(ps, version):
    return {"baseVersion": version, "runId": ps.manifest.get("runId"),
            "psId": ps.manifest.get("psId", "ps0")}


def instrument_commit(original):
    source = textwrap.dedent(inspect.getsource(original))
    def insert(after, line):
        nonlocal source
        if source.count(after) != 1:
            raise RuntimeError(f"unsupported commit source at {after!r}")
        spacing = after[:len(after)-len(after.lstrip())]
        source = source.replace(after, after+"\n"+spacing+line)
    insert("    self.commits[worker_id] = tokens",
           'event("seal_accepted", **context(self, version), workerId=worker_id, tokens=tokens)')
    insert('            self.version = result["version"]',
           'event("published", **context(self, version), version=self.version, contributions=dict(self.commits)); capture(self, event)')
    env = dict(original.__globals__, event=event, context=context, capture=capture)
    exec(compile(source, "<stock-commit-with-two-time-points>", "exec"), env)
    return env["commit"]


def install():
    original_recv = ps_module.recv_json
    def recv(sock):
        req = original_recv(sock)
        if isinstance(req, dict) and req.get("action") in ("upload", "aggregate", "download"):
            event("header_arrived", **{k:req.get(k) for k in
                  ("runId","psId","workerId","rank","action","tokens")}, baseVersion=req.get("version"))
        return req
    ps_module.recv_json = recv

    original_begin = PS.begin_transfer
    def begin(ps, name, rank, action, version, worker):
        target = original_begin(ps, name, rank, action, version, worker)
        event("transfer_admitted", **context(ps, version), workerId=name, rank=rank, action=action)
        return target
    PS.begin_transfer = begin

    original_complete = PS.complete_transfer
    def complete(ps, name, rank, action, version):
        result = original_complete(ps, name, rank, action, version)
        event("transfer_done", **context(ps, version), workerId=name, rank=rank, action=action)
        return result
    PS.complete_transfer = complete

    original_aggregate = PS.aggregate_uploads
    def aggregate(ps, uploads, weights):
        event("aggregate_begin", **context(ps, ps.version), contributions=dict(ps.commits))
        result = original_aggregate(ps, uploads, weights)
        event("aggregate_end", **context(ps, ps.version),
              serviceSeconds=result["totalSeconds"], applySeconds=result["applySeconds"],
              aggregateSeconds=result["aggregateSeconds"])
        return result
    PS.aggregate_uploads = aggregate
    PS.commit = instrument_commit(PS.commit)


def main():
    install()
    event("observer_ready", pid=os.getpid(), stock="bd4c787")
    if sys.argv[1:] == ["--check"]:
        return 0
    if sys.argv[1:4] != ["-m", "di_ps.distributed", "ps"]:
        raise ValueError("expected '-m di_ps.distributed ps ...'")
    from di_ps.distributed.cli import main as cli
    sys.argv = sys.argv[2:]
    return cli()


if __name__ == "__main__":
    raise SystemExit(main())
