"""Audit the pre-failure snapshot and native stdout without certifying a completed job."""
import json
from pathlib import Path

from dips_sim.contributions import score

base = Path(__file__).resolve().parents[1]
tag = "slow-native1"
job = base / tag / "jobs" / tag
records = base / tag / "records" / tag


def load(path):
    return json.loads(path.read_text())


def rows(path, prefix):
    return [json.loads(line.removeprefix(prefix)) for line in path.read_text().splitlines()
            if line.startswith(prefix)]


state = load(job / "state/master.json")
ps = load(job / "runs/ps0/result.json")
window = load(records / "window.json")
assert state["status"] == "FAILED" and state["durableStep"] == 0
assert state["reason"].endswith("TimeoutError: async checkpoint drain timed out")
assert ps["failure"] == "TimeoutError: async checkpoint drain timed out"
assert window["startsBeforeAnyDecision"]
assert window["end"]["snapshotUnixTime"] < state["snapshotUnixTime"]
assert window["start"]["runId"] == window["end"]["runId"] == state["runId"]
native_decisions = [e for e in state["events"] if e["event"] == "async-update-committed"]
ranks = {}
digests = {}
for worker in ("worker1", "worker2"):
    logfile = records / f"{worker}-native-stdout.log"
    steps = rows(logfile, "SFT step ")
    receipts = rows(logfile, "PS version published ")
    progress = load(job / "runs" / worker / "training/progress.json")
    assert len(steps) == len(receipts) == progress["localStep"]
    for step, (row, receipt) in enumerate(zip(steps, receipts, strict=True)):
        assert row["step"] == step and receipt["updateSequence"] == step + 1
        assert receipt["workerId"] == worker and receipt["processedTokens"] == row["supervisedTokens"] == 128
        assert row["injectedDelaySeconds"] == (262 if worker == "worker2" else 0)
        key = receipt["contributionId"]
        assert key not in digests
        digests[key] = receipt["decisionDigest"]
    # The native SFT and publication prints are emitted by rank zero only.
    # The commit digests below tie this stdout to the authoritative execution.
    ranks[worker] = {"rank": 0, "steps": steps, "syncs": [{"receipt": r} for r in receipts]}
for ledger in (native_decisions, ps["aggregations"]):
    assert len(ledger) == len(digests)
    assert {row["contributionId"]: row["decisionDigest"] for row in ledger} == digests

result = score(window["start"], window["end"], ranks, [*window["asyncLedger"], *native_decisions],
               window["stepsPerSync"], 0)
report = {
    "format": "observed-window-before-terminal-failure-v1",
    "status": state["status"],
    "reason": state["reason"],
    "lastDurableStep": state["durableStep"],
    "lastVersion": state["version"],
    "lastWorkerSequences": state["asyncState"]["workerSequences"],
    "windowClosedBeforeFailureSeconds": state["snapshotUnixTime"] - window["end"]["snapshotUnixTime"],
    "stepEvidence": "Native rank-zero stdout and Worker progress.json",
    "decisionEvidence": "Native stdout receipts, PS result, Master state, window database snapshot",
    "requestedDurationSeconds": window["requestedDurationSeconds"],
    "windowScore": result,
}
(base / tag / "failed-attempt-window.json").write_text(json.dumps(report, indent=2) + "\n")
print(report["status"], result["publishedTokensPerSecond"], [(w, r["processedTokens"]) for w, r in result["workers"].items()])
