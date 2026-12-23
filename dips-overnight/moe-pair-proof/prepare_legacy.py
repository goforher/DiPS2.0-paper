#!/usr/bin/env python3
"""Extract the legacy grouped-layout delta from captured parent/child sources.

Preserves the historical grouped dispatch/export/install/filter implementation,
but excludes the unused get_dim helper and new export timing statements.  The
PS-config variant adds only the five historical expert-shape propagation/schema
lines.  It intentionally does not add real-model geometry, alter attention
geometry, or change PS recipes.  This is a controlled extraction, not a claim of
minimum code or a complete model deployment.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


SEND_PATH = "3dps/param_server/client/megatron_send_recv.py"
CONFIG_PATH = "3dps/param_server/common/config.py"
PARENT_REV = "251747b9bd3b2ac34c9cb8626dafac5815265cf4"
CHILD_REV = "b2406ee773c3758ea6e052b83aaf125e64ed5102"


def sha256(value):
    return hashlib.sha256(value.encode()).hexdigest()


def source(record):
    assert record["rc"] == 0, record
    return record["stdout"]


def functions(text):
    return {n.name: n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}


def function_text(text, name):
    node = functions(text)[name]
    return "".join(text.splitlines(keepends=True)[node.lineno - 1:node.end_lineno])


def replace_once(text, before, after):
    assert text.count(before) == 1, (before, text.count(before))
    return text.replace(before, after, 1)


def patch_text(before, after, path):
    # Use Git's actual alignment, consistent with the historical numstat.
    # difflib aligns a nearby blank line differently in the dispatch hunk and
    # would add a spurious +1/-1 to this otherwise identical source change.
    with tempfile.TemporaryDirectory(prefix="dips-legacy-diff-") as tmp:
        (Path(tmp) / "before").write_text(before)
        (Path(tmp) / "after").write_text(after)
        result = subprocess.run(
            ["git", "diff", "--no-index", "--no-ext-diff", "--no-textconv",
             "--no-color", "--src-prefix=a/", "--dst-prefix=b/", "before", "after"],
            cwd=tmp, capture_output=True, text=True,
        )
        assert result.returncode in (0, 1), result.stderr
        lines = result.stdout.splitlines(keepends=True)
    assert lines[0] == "diff --git a/before b/after\n"
    lines[0] = f"diff --git a/{path} b/{path}\n"
    lines = [f"--- a/{path}\n" if line == "--- a/before\n" else
             f"+++ b/{path}\n" if line == "+++ b/after\n" else line for line in lines]
    return "".join(lines)


def numstat(patch):
    result = subprocess.run(["git", "apply", "--numstat", "-"], input=patch,
                            text=True, capture_output=True, check=True)
    rows = []
    for line in result.stdout.splitlines():
        added, deleted, path = line.split("\t", 2)
        rows.append({"path": path, "added": int(added), "deleted": int(deleted)})
    return {"files": rows, "file_count": len(rows),
            "added": sum(r["added"] for r in rows),
            "deleted": sum(r["deleted"] for r in rows),
            "line_edits": sum(r["added"] + r["deleted"] for r in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.root.resolve()
    raw_path = root / "legacy-functions.json"
    evidence = json.loads(raw_path.read_text())
    parent_send, child_send, parent_config, child_config = (
        source(evidence[k]) for k in ("parent_send", "child_send", "parent_config", "child_config")
    )

    variant_send = replace_once(child_send, function_text(child_send, "get_dim") + "\n\n", "")
    grouped = function_text(variant_send, "get_send_state_dict_ep_using_grouped_mlp")
    trimmed_grouped = replace_once(grouped,
        "        if is_rank_for_log():\n            start_ts = time.time()\n", "")
    trimmed_grouped = replace_once(trimmed_grouped,
        '        if is_rank_for_log():\n            end_ts = time.time()\n'
        '            logger.info(f"get_send_state_dict_ep cost: {end_ts-start_ts:.3f}")\n', "")
    variant_send = replace_once(variant_send, grouped, trimmed_grouped)
    assert "from megatron.training import get_args\n" in variant_send
    assert "def get_dim(" not in variant_send
    # Removing observation-only timing leaves the historical whitespace intact.
    # Functions unrelated to the grouped-layout delta must remain unchanged.
    replaced = {"get_send_state_dict_ep", "recover_local_state_ep", "_filter_moe_state_dict"}
    parent_funcs, variant_funcs = functions(parent_send), functions(variant_send)
    for name, node in parent_funcs.items():
        if name not in replaced:
            assert ast.dump(node) == ast.dump(variant_funcs[name]), name
    assert function_text(parent_send, "_filter_moe_state_dict").replace(
        "def _filter_moe_state_dict(", "def _filter_moe_state_dict_using_sequential_mlp(", 1
    ) == function_text(variant_send, "_filter_moe_state_dict_using_sequential_mlp")
    for name in ("get_send_state_dict_ep", "recover_local_state_ep"):
        assert "get_expert_tensor_parallel_world_size() == 1" in function_text(variant_send, name)

    variant_config = parent_config
    additions = [
        ('NUM_EXPERTS = MODEL_PARAM_DICT[model_type]["NUM_EXPERTS"]\n',
         'MOE_INTERMEDIATE_SIZE = MODEL_PARAM_DICT[model_type].get("MOE_INTERMEDIATE_SIZE", 0)\n'),
        ('    num_experts=NUM_EXPERTS,\n', '    moe_intermediate_size=MOE_INTERMEDIATE_SIZE,\n'),
        ('    kv_dim = attn_head_dim * num_kv_attention_heads\n',
         "    moe_intermediate_size = config.get('moe_intermediate_size')\n"),
        ('        "input_layernorm.bias": {"shape": (hidden_size, ), "dtype": torch.bfloat16},\n',
         '        "mlp.experts.weight1": {"shape": (hidden_size, moe_intermediate_size*num_experts*2), "dtype": torch.bfloat16},\n'
         '        "mlp.experts.weight2": {"shape": (moe_intermediate_size*num_experts, hidden_size), "dtype": torch.bfloat16},\n'),
    ]
    for anchor, added in additions:
        assert added in child_config, added
        variant_config = replace_once(variant_config, anchor, anchor + added)
    assert '"self_attention.linear_proj.weight": {"shape": (hidden_size, hidden_size)' in variant_config
    assert "QWEN_3_30B_A3B" not in variant_config
    # Existing source-level expert-DP compatibility helpers are useful for the
    # isolated harness; preserve them verbatim rather than reimplementing them.
    helper_names = ("get_expert_data_parallel_rank", "get_expert_data_parallel_group")
    helper_source = "from megatron.core import parallel_state\n\n\n" + "\n\n".join(
        function_text(parent_send, name) for name in helper_names
    )
    for name in helper_names:
        assert function_text(parent_send, name) == function_text(variant_send, name)
        assert ast.dump(functions(helper_source)[name]) == ast.dump(parent_funcs[name])

    send_delta = patch_text(parent_send, variant_send, SEND_PATH)
    config_delta = patch_text(parent_config, variant_config, CONFIG_PATH)
    combined_delta = send_delta + config_delta
    send_stats, config_stats = numstat(send_delta), numstat(config_delta)
    assert (send_stats["added"], send_stats["deleted"]) == (120, 2)
    assert (config_stats["added"], config_stats["deleted"]) == (5, 0)
    for name, text in (("parent-send", parent_send), ("historical-child-send", child_send),
                       ("grouped-only-send", variant_send), ("parent-config", parent_config),
                       ("historical-child-config", child_config), ("grouped-only-config", variant_config),
                       ("expert-dp-helpers", helper_source)):
        compile(text, "legacy-" + name + ".py", "exec")
    with tempfile.TemporaryDirectory(prefix="dips-legacy-layout-") as tmp:
        for rel, text in ((SEND_PATH, parent_send), (CONFIG_PATH, parent_config)):
            path = Path(tmp) / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        subprocess.run(["git", "apply", "--check", "-"], input=combined_delta,
                       cwd=tmp, text=True, capture_output=True, check=True)
        subprocess.run(["git", "apply", "-"], input=combined_delta,
                       cwd=tmp, text=True, capture_output=True, check=True)
        for rel, text in ((SEND_PATH, variant_send), (CONFIG_PATH, variant_config)):
            actual = (Path(tmp) / rel).read_text()
            assert actual == text
            compile(actual, rel, "exec")

    output = {
        "scope": "isolated legacy grouped-expert export/install dispatch and PS expert shape schema",
        "diff_method": "git diff --no-index default hunk alignment; git apply --numstat",
        "parent_commit": PARENT_REV, "child_commit": CHILD_REV,
        "fixed_condition": {"etp": 1},
        "legacy_grouped_only_send": send_stats,
        "legacy_grouped_only_config": config_stats,
        "legacy_grouped_only_combined": numstat(combined_delta),
        "historical_send_delta": numstat(patch_text(parent_send, child_send, SEND_PATH)),
        "historical_config_delta": numstat(patch_text(parent_config, child_config, CONFIG_PATH)),
        "config_additions": [addition for _, addition in additions],
        "removed_from_historical_send_child": {
            "get_dim_function_and_two_following_blank_lines": 8,
            "new_export_timing_statements": 5,
        },
        "extracted_unchanged_helpers": {
            name: {"parent_line": parent_funcs[name].lineno,
                   "parent_end_line": parent_funcs[name].end_lineno,
                   "sha256": sha256(function_text(parent_send, name))}
            for name in helper_names
        },
        "boundaries": [
            "127 line edits is the isolated grouped-layout exchange/schema delta, not a complete Qwen3-30B-A3B-Base deployment cost.",
            "No real-target geometry, checkpoint path, attention output shape change, PS optimizer/threshold change, or patch-initialization change is included.",
            "The five schema lines preserve the historical configuration propagation; their individual necessity has not been established by execution.",
            "The old default model geometry is retained. A harness or deployment must separately supply the target dimensions and moe_intermediate_size.",
            "get_expert_data_parallel_rank/group are unchanged compatibility functions from the parent, not newly written cost.",
            "Compile/apply checks do not establish forward, optimizer, PS transport or numerical correctness.",
            "This is a controlled extraction from historical code, not a historical standalone commit or a proven minimal patch.",
        ],
        "checks": {
            "git_apply_check": True, "git_apply_matches_saved_variants": True,
            "python_compile_parent_child_variants_helpers": True,
            "unrelated_send_functions_unchanged": True,
            "expert_dp_compat_helpers_unchanged_and_extractable": True,
            "get_args_import_retained": True,
            "attention_output_shape_and_model_selection_unchanged": True,
            "runtime_numerical_test_performed_by_this_script": False,
        },
        "sha256": {
            "legacy_functions_json": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            "parent_send": sha256(parent_send), "child_send": sha256(child_send),
            "variant_send": sha256(variant_send), "send_patch": sha256(send_delta),
            "parent_config": sha256(parent_config), "child_config": sha256(child_config),
            "variant_config": sha256(variant_config), "config_patch": sha256(config_delta),
            "combined_patch": sha256(combined_delta), "helper_source": sha256(helper_source),
        },
    }
    variants = root / "variants"
    variants.mkdir(exist_ok=True)
    for name, content in {
        "legacy-parent-send.py": parent_send,
        "legacy-historical-child-send.py": child_send,
        "legacy-grouped-only-send.py": variant_send,
        "legacy-grouped-only-send.patch": send_delta,
        "legacy-parent-config.py": parent_config,
        "legacy-historical-child-config.py": child_config,
        "legacy-grouped-only-config.py": variant_config,
        "legacy-grouped-only-config.patch": config_delta,
        "legacy-grouped-only.patch": combined_delta,
        "legacy-expert-dp-helpers.py": helper_source,
    }.items():
        (variants / name).write_text(content)
    (root / "legacy-variant-counts.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "scope": output["scope"],
                      "combined": output["legacy_grouped_only_combined"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
