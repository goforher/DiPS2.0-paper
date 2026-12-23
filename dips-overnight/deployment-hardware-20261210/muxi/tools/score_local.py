"""Score archived C500 trials and reconcile every rank, Worker, PS and Master."""
import argparse
import json
from pathlib import Path

from dips_sim.contributions import main as score

BASE = Path(__file__).resolve().parents[1]
TAGS = ("fast-native2", "normal-native1", "slow-native2")
DECISION_FIELDS = (
    "eventIndex", "updateSequence", "action", "lag", "version",
    "processedTokens", "appliedTokens",
)


def load(path):
    return json.loads(path.read_text())


def verify_ranks(job, worker_id, snapshot, expected_delay):
    expected_steps = snapshot["durableStep"]
    training_dir = job / "runs" / worker_id / "training"
    for index in range(4):
        rank = load(training_dir / f"rank-{index}.json")
        assert rank["jobId"] == snapshot["jobId"]
        assert rank["runId"] == snapshot["runId"] and rank["workerId"] == worker_id
        assert (rank["rank"], rank["pp"], rank["tp"], rank["dp"]) == (index, 4, 1, 1)
        assert rank["localStep"] == expected_steps and rank["completedVersion"] == snapshot["version"]
        assert len(rank["steps"]) == expected_steps
        for step, row in enumerate(rank["steps"]):
            assert row["step"] == step and row["supervisedTokens"] == 128
            assert row["optimizerStepSucceeded"] and row["injectedDelaySeconds"] == expected_delay
            assert row["completedUnixTime"] - row["startedUnixTime"] >= expected_delay
        if index == 0:
            rank_zero = rank
    assert len(rank_zero["syncs"]) == expected_steps
    return rank_zero


def score_trial(tag):
    job = BASE / tag / "jobs" / tag
    records = BASE / tag / "records" / tag
    master = load(job / "master.json")
    snapshot = load(job / "state/master.json")
    ps = load(job / "runs/ps0/result.json")
    assert snapshot["status"] == "SUCCEEDED" and not snapshot["unconfirmedCleanup"]
    assert snapshot["durableStep"] == master["steps"] and ps["version"] == snapshot["version"]
    assert ps.get("failure") is None
    policy = load(BASE / tag / "control/measurement-policy.json")
    window_file = records / ("formal-window.json" if tag == "fast-native2" else "window.json")
    window = load(window_file)
    assert window["startsBeforeAnyDecision"]
    assert window["start"]["runId"] == window["end"]["runId"] == snapshot["runId"]

    digests = {}
    workers = {}
    for worker in master["workers"]:
        worker_id = worker["id"]
        delayed = tag == "slow-native2" and worker_id == "worker2"
        delay = policy["slowWorkerDelaySeconds"] if delayed else 0
        rank = verify_ranks(job, worker_id, snapshot, delay)
        decisions = []
        for sync in rank["syncs"]:
            receipt = sync["receipt"]
            key = receipt["contributionId"]
            assert receipt["workerId"] == worker_id and key not in digests
            assert receipt["processedTokens"] == 128
            digests[key] = receipt["decisionDigest"]
            decisions.append({field: receipt[field] for field in DECISION_FIELDS})
        workers[worker_id] = {
            "decisions": decisions,
            "processedTokens": sum(row["processedTokens"] for row in decisions),
            "appliedTokens": sum(row["appliedTokens"] for row in decisions),
            "injectedDelaySecondsPerLocalStep": delay,
        }

    master_ledger = [d for d in snapshot["events"] if d["event"] == "async-update-committed"]
    for ledger in (ps["aggregations"], master_ledger):
        assert len(ledger) == len(digests)
        assert {d["contributionId"]: d["decisionDigest"] for d in ledger} == digests

    result = BASE / tag / "fixed-window-score.json"
    args = ["score", "--job", str(job), "--window", str(window_file),
            "--clock-error-seconds", "0", "--out", str(result)]
    if tag == "normal-native1":
        baseline = BASE / "fast-native2/fixed-window-score.json"
        args.extend(["--baseline", str(baseline), "--confirm-baseline-controls"])
    score(args)
    summary = {
        "status": snapshot["status"],
        "runId": snapshot["runId"],
        "jobId": snapshot["jobId"],
        "events": len(digests),
        "finalVersion": snapshot["version"],
        "durableStep": snapshot["durableStep"],
        "roleFailure": ps.get("failure"),
        "runtimeFailure": ps.get("runtimeFailure"),
        "workers": workers,
        "verifiedRankCount": 4 * len(workers),
    }
    (BASE / tag / "verified-durable-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(tag, summary["finalVersion"], len(digests), load(result)["publishedTokensPerSecond"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", choices=TAGS)
    score_trial(parser.parse_args().tag)
