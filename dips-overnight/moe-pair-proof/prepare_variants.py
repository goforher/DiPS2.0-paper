#!/usr/bin/env python3
"""Prepare the isolated *modern layout* variant from captured Git sources.

This does not create a complete grouped-GEMM backend or claim a family-support
cost.  It removes only the unused ``etp`` argument from the historical child
layout, retaining the selector and the actual native storage views.  The fixed
comparison condition is TP=ETP=1.  No remote access or accelerator is used.
"""

import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


SOURCE_PATH = "src/di_ps/models/qwen_layout.py"
PARENT_REV = "215c5c6f14968a7f2a6a35a97b77d4bc3e72ccea"
CHILD_REV = "af940b016aba3a80f7b881caafcac253e3f55b7c"


def sha256(value):
    return hashlib.sha256(value.encode()).hexdigest()


def source(record):
    assert record["rc"] == 0, record
    return record["stdout"]


def patch_text(before, after):
    return (
        f"diff --git a/{SOURCE_PATH} b/{SOURCE_PATH}\n"
        + "".join(difflib.unified_diff(
            before.splitlines(keepends=True), after.splitlines(keepends=True),
            fromfile="a/" + SOURCE_PATH, tofile="b/" + SOURCE_PATH,
        ))
    )


def numstat(patch):
    result = subprocess.run(
        ["git", "apply", "--numstat", "-"], input=patch,
        text=True, capture_output=True, check=True,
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


def function_ast(text, name):
    return next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.root.resolve()
    raw_path = root / "grouped-history.json"
    evidence = json.loads(raw_path.read_text())
    parent = source(evidence["parent_layout"])
    child = source(evidence["child_layout"])
    unused_argument = "    etp: int | None = None,\n"
    assert child.count(unused_argument) == 1
    variant = child.replace(unused_argument, "", 1)
    parent_fn = function_ast(parent, "native_bindings")
    variant_fn = function_ast(variant, "native_bindings")
    assert [a.arg for a in variant_fn.args.args] == (
        [a.arg for a in parent_fn.args.args] + ["moe_expert_backend"]
    )
    assert ast.literal_eval(variant_fn.args.defaults[-1]) == "sequential"
    assert not any(isinstance(n, ast.Name) and n.id == "etp" for n in ast.walk(ast.parse(variant)))
    # All functions outside the layout binding remain byte-for-byte unchanged
    # at the syntax-tree level (locations intentionally excluded).
    for name in ("geometry", "parameter_stage"):
        assert ast.dump(function_ast(parent, name)) == ast.dump(function_ast(variant, name))
    expected_views = (
        'values[native + "mlp.experts.impl.weight1"].view(count, hidden, -1)',
        'values[native + "mlp.experts.impl.weight2"].view(count, -1, hidden)',
        'w1[local_expert].transpose(0, 1).chunk(2, dim=0)',
        'w2[local_expert].transpose(0, 1)',
    )
    for line in expected_views:
        assert line in variant
    for name, text in (("parent", parent), ("historical-child", child), ("grouped-only", variant)):
        compile(text, f"modern-{name}.py", "exec")

    delta = patch_text(parent, variant)
    full_layout_delta = patch_text(parent, child)
    with tempfile.TemporaryDirectory(prefix="dips-modern-layout-") as tmp:
        target = Path(tmp) / SOURCE_PATH
        target.parent.mkdir(parents=True)
        target.write_text(parent)
        subprocess.run(["git", "apply", "--check", "-"], input=delta,
                       cwd=tmp, text=True, capture_output=True, check=True)
        subprocess.run(["git", "apply", "-"], input=delta,
                       cwd=tmp, text=True, capture_output=True, check=True)
        assert target.read_text() == variant
        compile(target.read_text(), str(target), "exec")

    stats = numstat(delta)
    assert stats["added"] == 11 and stats["deleted"] == 2
    all_history = numstat(source(evidence["grouped_delta"]))
    src_history = [r for r in all_history["files"] if r["path"].startswith("src/")]
    backend_paths = {
        "src/di_ps/models/megatron_qwen.py",
        "src/di_ps/models/megatron_grouped_experts.py",
        "src/di_ps/models/moe.py",
    }
    output = {
        "scope": "isolated modern grouped-expert native binding capability",
        "fixed_condition": {"tp": 1, "etp": 1},
        "parent_commit": PARENT_REV,
        "child_commit": CHILD_REV,
        "source_path": SOURCE_PATH,
        "construction": "historical child layout with only unused etp argument removed",
        "removed_from_historical_child": unused_argument.rstrip("\n"),
        "modern_grouped_only": stats,
        "historical_layout_delta_including_etp_argument": numstat(full_layout_delta),
        "historical_commit_all_paths": all_history,
        "historical_commit_src_paths": {
            "files": src_history,
            "file_count": len(src_history),
            "added": sum(r["added"] for r in src_history),
            "deleted": sum(r["deleted"] for r in src_history),
            "line_edits": sum(r["added"] + r["deleted"] for r in src_history),
        },
        "additional_backend_and_policy_changes_not_in_layout_variant": [
            r for r in src_history if r["path"] in backend_paths
        ],
        "boundaries": [
            "13 line edits is the isolated parameter-layout patch, not full grouped-GEMM or model-family support cost.",
            "Historical parent already has the Qwen3 MoE parameter schema; no new schema is built here.",
            "GroupedMLP implementation, BF16GroupedExperts wrapper, selector propagation, runtime policy, checkpoint metadata and ETP changes are not included in this isolated variant.",
            "The isolated binding expects the actual wrapper-native mlp.experts.impl.weight1/weight2 names; it does not rename vendor tensors.",
            "Compile/apply checks do not establish forward, optimizer, PS exchange or numerical correctness.",
            "This is a controlled extraction from historical code, not a historical standalone commit or a proven minimal patch.",
        ],
        "checks": {
            "git_apply_check": True,
            "git_apply_matches_saved_variant": True,
            "python_compile_parent_child_variant": True,
            "other_layout_functions_unchanged": True,
            "default_sequential_selector_preserved": True,
            "etp_parameter_removed_without_remaining_etp_references": True,
            "runtime_numerical_test_performed_by_this_script": False,
        },
        "sha256": {
            "grouped_history_json": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            "parent": sha256(parent), "historical_child": sha256(child),
            "variant": sha256(variant), "variant_patch": sha256(delta),
        },
    }
    variants = root / "variants"
    variants.mkdir(exist_ok=True)
    for name, content in {
        "modern-parent.py": parent,
        "modern-historical-child.py": child,
        "modern-grouped-only.py": variant,
        "modern-grouped-only.patch": delta,
        "modern-historical-layout.patch": full_layout_delta,
    }.items():
        (variants / name).write_text(content)
    (root / "variant-counts.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "modern_grouped_only": stats,
                      "scope": output["scope"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
