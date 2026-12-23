#!/usr/bin/env python3
"""Recompute recorded Git line edits; requires Python 3 and Git, no SSH/GPU.

The output describes commit scope, not minimum implementation effort or time.
"""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def numstat(filename):
    result = subprocess.run(
        ["git", "apply", "--numstat", str(ROOT / filename)],
        check=True, capture_output=True, text=True,
    )
    rows = []
    for line in result.stdout.splitlines():
        added, deleted, path = line.split("\t", 2)
        rows.append({"path": path, "added": int(added), "deleted": int(deleted)})
    return {
        "files": rows,
        "file_count": len(rows),
        "added": sum(r["added"] for r in rows),
        "deleted": sum(r["deleted"] for r in rows),
        "line_edits": sum(r["added"] + r["deleted"] for r in rows),
    }


def main():
    checks = json.loads((ROOT / "commit-checks.json").read_text())
    origins = json.loads((ROOT / "moe-origins.json").read_text())
    sources = json.loads((ROOT / "moe-source.json").read_text())
    selection = json.loads((ROOT / "selection.json").read_text())
    report = {
        "definition": "line_edits = added + deleted, including comments and whitespace",
        "old_two_target_moe_commit": numstat("old_moe_patch.patch"),
        "predecessor_moe_and_backend_commit_src_only": numstat("new_origins_patch.patch"),
        "glm0414_commit_src_only": numstat("glm_patch.patch"),
        "old_edge": checks["old_edge"]["stdout"].strip(),
        "predecessor_edge": checks["new_origins_edge"]["stdout"].strip(),
    }
    assert report["old_two_target_moe_commit"]["line_edits"] == 222
    assert report["predecessor_moe_and_backend_commit_src_only"]["line_edits"] == 1420
    assert report["glm0414_commit_src_only"]["line_edits"] == 192
    assert sum(r["added"] for r in selection["attribution"]) == 211
    assert sum(r["deleted"] for r in selection["attribution"]) == 11
    shared = [r for r in selection["attribution"] if r["category"] in
              selection["shared_layout_changes"]["components"]]
    assert sum(r["added"] + r["deleted"] for r in shared) == 129
    report["manual_attribution_total_matches_raw_diff"] = True
    report["attribution_note"] = "Totals are checked; causal necessity is not established by counting."
    assert "qwen3_moe" in checks["new_initial_qwen"]["stdout"]
    assert "num_moe_experts=config[\"num_experts\"]" in origins["prior_moe_implementation"]["stdout"]
    assert 'QWEN3_MOE = _adapter("qwen3_moe")' in sources["new_qwen_interface"]["stdout"]
    assert "Qwen3-30B-A3B-Base_for_ps" in sources["old_moe_patch"]["stdout"]
    report["source_checks"] = {
        "old_checkpoint_path_is_base_variant": True,
        "moe_exists_at_new_repository_initial_import": True,
        "moe_native_builder_exists_before_adapter_registration": True,
        "adapter_registration_is_not_first_moe_support": True,
        "training_or_numerical_acceptance_test_run_here": False,
    }
    report["interpretation"] = (
        "These mixed-scope commits are not a paired adaptation-cost measurement. "
        "In particular, neither 222-to-0 nor 222-to-1420 is a valid effort comparison."
    )
    report["input_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(ROOT.iterdir())
        if p.is_file() and p.suffix in (".patch", ".py", ".json")
        and p.name != "recomputed.json"
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
