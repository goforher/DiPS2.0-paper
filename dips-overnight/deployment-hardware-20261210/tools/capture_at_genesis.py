"""Start a native async contribution window at the first durable training cut.

Run next to the committed contributions.py scorer on the Master host, using the
native training interpreter. Start the observer before launching the job.
"""

import argparse
import json
import time
from pathlib import Path

from contributions import capture
from di_ps.distributed.common import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--seconds", required=True, type=float)
    parser.add_argument("--timeout", type=float, default=1200)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    # Import before the trigger so package startup does not move the first snapshot.
    import psycopg  # noqa: F401
    from di_ps.metadata.distributed_checkpoints import PROFILE  # noqa: F401

    master = json.loads((args.job / "master.json").read_text())
    path = args.job / master["stateFile"]
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        if path.exists():
            state = json.loads(path.read_text())
            if state["jobId"] != master["jobId"]:
                raise ValueError("Master snapshot belongs to a different job")
            if state["status"] in ("FAILED", "CANCELLED", "STOPPING", "SUCCEEDED"):
                raise RuntimeError("job ended before the observer saw the genesis cut")
            if state["status"] == "RUNNING" and state.get("durableStep") == 0:
                window = capture(args.job, args.seconds)
                window["trigger"] = "first observed RUNNING Master snapshot with durableStep=0"
                window["triggerSnapshotUnixTime"] = state["snapshotUnixTime"]
                window["startsBeforeAnyDecision"] = window["start"]["asyncState"]["eventIndex"] == 0
                atomic_json(args.out, window)
                if not window["startsBeforeAnyDecision"]:
                    raise RuntimeError("capture missed genesis; see saved window before comparing controls")
                return
        time.sleep(0.02)
    raise TimeoutError("no durable genesis before timeout")


if __name__ == "__main__":
    main()
