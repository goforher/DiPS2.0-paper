#!/usr/bin/env python3
"""Wait for the pinned download, then convert and verify on MuXi CPU only.

This script never launches a training role or exposes an accelerator device.
It operates exclusively in a fresh task directory; source repositories stay intact.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

IMAGE = "sha256:912c1213ff84d82807907cf82690e6eef9ffdee1e2303c15bfeb3b6081d3f53d"
REVISION = "1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9"
LABEL = "dips.moe-full-pair=20261210"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    assert root.name == "moe-full-pair-20261210"
    output = root / "outputs"
    output.mkdir(exist_ok=True)
    assert not (root / "CPU-STAGE-RESULT.json").exists()
    started = time.time()
    status = {"status": "WAITING_FOR_DOWNLOAD", "pid": os.getpid(),
              "started_unix": started, "gpu_exposed": False,
              "source_revision": REVISION, "image": IMAGE, "stages": []}

    def save():
        (root / "CPU-STAGE-STATUS.json").write_text(json.dumps(status, indent=2) + "\n")

    save()
    try:
        deadline = time.monotonic() + 7200
        while not (root / "DOWNLOAD-READY.json").exists():
            assert time.monotonic() < deadline, "Download not complete within CPU-stage waiting budget"
            assert not (root / "DOWNLOAD-FAILED.json").exists(), "Download reported failure"
            time.sleep(10)
        status["download_receipt_sha256"] = hashlib.sha256(
            (root / "DOWNLOAD-READY.json").read_bytes()).hexdigest()
        ready = json.loads((root / "DOWNLOAD-READY.json").read_text())
        assert ready["status"] == "READY" and ready["revision"] == REVISION
        assert ready["repository"] == "Qwen/Qwen3-30B-A3B-Base"
        assert len(ready["files_sha256"]) == 25
        status["download_receipt"] = ready
        memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        available_kb = int(memory["MemAvailable"].split()[0])
        assert available_kb > 450 * 1024 * 1024, "Less than 450 GiB available host RAM"
        status["mem_available_before_kb"] = available_kb
        stages = [
            ("convert", "legacy_convert.py", ["--hf", "/model", "--output", "/outputs/qwen3-moe-flat-fp32.pt",
                "--dtype", "float32", "--threads", "8", "--hf-revision", REVISION, "--expert-layout", "sequential"]),
            ("verify", "verify_converter.py", ["--hf", "/model", "--checkpoint", "/outputs/qwen3-moe-flat-fp32.pt",
                "--output", "/outputs/conversion-verification.json", "--threads", "8", "--hash-checkpoint",
                "--expert-layout", "sequential"]),
        ]
        for name, script, arguments in stages:
            status["status"] = name.upper()
            save()
            container = "moe-full-cpu-" + name + "-20261210"
            cid_path = root / (name + ".cid")
            assert not cid_path.exists(), cid_path
            cmd = ["docker", "run", "--rm", "--name", container, "--label", LABEL,
                "--cidfile", str(cid_path), "--network", "none", "--read-only", "--cpus", "8",
                "--memory", "384g", "--memory-swap", "384g", "--pids-limit", "512",
                "--tmpfs", "/tmp:rw,size=4g", "--user", f"{os.getuid()}:{os.getgid()}",
                "-e", "CUDA_VISIBLE_DEVICES=", "-e", "OMP_NUM_THREADS=8", "-e", "MKL_NUM_THREADS=8",
                "-e", "LD_LIBRARY_PATH=/opt/mxdriver/lib:/opt/maca/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib",
                "-v", "/opt/mxdriver:/opt/mxdriver:ro", "-v", f"{root / 'model'}:/model:ro",
                "-v", f"{root / 'tools'}:/probe:ro", "-v", f"{output}:/outputs:rw",
                "--entrypoint", "/opt/di-ps-venv/bin/python", IMAGE, "-u", "/probe/" + script, *arguments]
            record = {"name": name, "argv": cmd, "start_unix": time.time(),
                      "script_sha256": hashlib.sha256((root / "tools" / script).read_bytes()).hexdigest()}
            status["stages"].append(record)
            save()
            with (root / ("cpu-" + name + ".log")).open("x") as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
                try:
                    rc = proc.wait(timeout=3600)
                except subprocess.TimeoutExpired:
                    # Stop only the exact recorded container belonging to this stage.
                    cid = cid_path.read_text().strip()
                    inspected = json.loads(subprocess.check_output(["docker", "inspect", cid], text=True))[0]
                    assert inspected["Config"]["Labels"].get("dips.moe-full-pair") == "20261210"
                    subprocess.run(["docker", "stop", "--time", "20", cid], check=True)
                    proc.wait(timeout=60)
                    raise RuntimeError(name + " exceeded one-hour CPU-stage budget")
            record.update(returncode=rc, end_unix=time.time())
            record["wall_seconds"] = record["end_unix"] - record["start_unix"]
            save()
            assert rc == 0, (name, rc)
        verification = json.loads((output / "conversion-verification.json").read_text())
        assert verification["status"] == "PASS"
        assert verification["canonical_count"] == 18867
        assert verification["verified_numel"] == 30532122624
        assert verification["native_count"] == 12627
        status.update(status="PASS", finished_unix=time.time(),
            verification_summary={k: v for k, v in verification.items() if k != "canonical_results"},
            boundary="CPU checkpoint conversion and inverse equality only; no training or PS acceptance")
    except BaseException as error:
        status.update(status="FAIL", finished_unix=time.time(), error=repr(error))
        save()
        (root / "CPU-STAGE-RESULT.json").write_text(json.dumps(status, indent=2) + "\n")
        raise
    save()
    (root / "CPU-STAGE-RESULT.json").write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    main()
