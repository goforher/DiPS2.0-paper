"""Summarize native Master intervals and concurrent rank RPCs from the receipts."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def overlap_counts(workers):
    intervals = defaultdict(list)
    for name, worker in workers.items():
        for rank in range(worker["tensorParallelSize"]):
            for transfer in worker[f"rank{rank}"]:
                action = transfer["action"]
                version = transfer["version"]
                # Both outer downloads sit outside the measured update sequence.
                if action == "download" and version in (0, 18):
                    continue
                end = transfer["completedUnixTime"]
                intervals[name, action, version].append((end - transfer["seconds"], end))
    overlapping = 0
    for (name, _, _), group in intervals.items():
        if len(group) != workers[name]["tensorParallelSize"]:
            raise ValueError("Missing rank transfer")
        overlapping += max(start for start, _ in group) < min(end for _, end in group)
    return overlapping, len(intervals)


def main():
    root = Path(__file__).resolve().parents[1]
    print("run       first_publication_s   median_interval_s    overlapping_rpc_groups/all")
    for run in sorted((root / "evidence").glob("npu-*")):
        measurement = read(run / "measurement.json")
        timings = read(run / "phase-timings.json")
        stamps = [event["placementMonotonicNs"] for event in measurement["commits"]]
        first = (stamps[0] - measurement["runningNs"]) / 1e9
        interval = median((end - start) / 1e9 for start, end in zip(stamps, stamps[1:]))
        overlap, groups = overlap_counts(timings["workers"])
        print(f"{run.name:<9} {first:>18.3f} {interval:>19.3f} {overlap:>20}/{groups}")


if __name__ == "__main__":
    main()
