"""Instrument a fresh copy of the native bd4c787 Worker used for the C500 layout study."""
from pathlib import Path
import hashlib
import json
import sys

path = Path(sys.argv[1])
raw = path.read_text()
patched = raw
def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("unexpected native Worker source: " + old)
    return source.replace(old, new)
patched = replace_once(patched, '        "jobId": manifest["jobId"],', '        "jobId": manifest["jobId"],\n        "workerId": manifest["workerId"],\n        "runId": manifest["runId"],')
patched = replace_once(patched, '        row = training_runtime.train_step(', '''        step_started_wall = time.time()
        extra_delay = float(os.environ.get("DIPS_STUDY_SLOW_SECONDS", "0")) if manifest["workerId"] == "worker2" else 0.0
        if extra_delay:
            time.sleep(extra_delay)
        row = training_runtime.train_step(''')
patched = replace_once(patched,'        if not math.isfinite(row["loss"]):','''        row.update(startedUnixTime=step_started_wall, completedUnixTime=time.time(), injectedDelaySeconds=extra_delay)
        if not math.isfinite(row["loss"]):''')
compile(patched,str(path),"exec")
path.write_text(patched)
print(json.dumps({"originalSha256":hashlib.sha256(raw.encode()).hexdigest(),"modifiedSha256":hashlib.sha256(patched.encode()).hexdigest()}))
