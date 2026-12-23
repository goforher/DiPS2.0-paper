"""Standalone Master timing adapter for native Di-PS hardware runs and CPU replay."""

import copy
import hashlib
import json
import sys
import time
from pathlib import Path


def prediction_digest(path):
    value = json.loads(path.read_text())
    canonical = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(canonical).hexdigest()


class MasterEvents(list):
    def __init__(self, events, prediction_digest):
        super().__init__(events)
        self.prediction_digest = prediction_digest

    def __deepcopy__(self, memo):
        # The native status RPC copies snapshots; retain the original transition times.
        return copy.deepcopy(list(self), memo)

    def append(self, event):
        if event["event"] == "running":
            event = dict(event, placementPredictionDigest=self.prediction_digest)
        if event["event"] in ("running", "global-round-committed"):
            event = dict(event, placementMonotonicNs=time.monotonic_ns())
        super().append(event)


def install_master_timing(coordinator, study, *, force=False):
    """Add timestamps at native state transitions when the study opts in."""
    original = coordinator.__init__

    def timed_init(self, config, *args, **kwargs):
        original(self, config, *args, **kwargs)
        if force or config.get("simulationPlacementTiming"):
            frozen = study / "frozen-prediction.json"
            self.events = MasterEvents(self.events, prediction_digest(frozen) if frozen.exists() else None)

    coordinator.__init__ = timed_init


def main():
    # Run as the Master command prefix in the actual Di-PS training environment.
    # The regular Di-PS launcher appends the module, role and enrolled run ID.
    args = sys.argv[1:]
    if len(args) < 6 or args[0] != "--study" or args[2:5] != ["-m", "di_ps.distributed", "master"]:
        raise SystemExit("usage: placement_clock.py --study DIR -m di_ps.distributed master --config PATH [--run-id ID]")
    study = Path(args[1]).resolve()
    if not (study / "frozen-prediction.json").is_file():
        raise SystemExit("supply both frozen predictions before launching hardware trials")
    from di_ps.distributed.cli import main as native_main
    from di_ps.distributed.master import Coordinator

    install_master_timing(Coordinator, study, force=True)
    sys.argv = ["di_ps.distributed", *args[4:]]
    return native_main()


if __name__ == "__main__":
    raise SystemExit(main())
