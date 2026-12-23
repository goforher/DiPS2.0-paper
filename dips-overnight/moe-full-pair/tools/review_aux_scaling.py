#!/usr/bin/env python3
"""Offline source comparison and algebra check; no torch/model execution."""
import ast
import hashlib
import json
from decimal import Decimal
from pathlib import Path

root = Path(__file__).resolve().parents[1]
old_entries = json.loads((root / "legacy-training-entry.json").read_text())
old_utils = json.loads((root / "legacy-moe-utils.json").read_text())
new_entries = json.loads(json.loads((root / "modern-aux-vendor.json").read_text())["stdout"])
old = {
    "router": old_entries["megatron/core/transformer/moe/router.py"]["stdout"],
    "utils": old_utils["stdout"],
    "schedule": old_entries["megatron/core/pipeline_parallel/schedules.py"]["stdout"],
    "ddp": old_entries["megatron/core/distributed/distributed_data_parallel.py"]["stdout"],
    "optimizer": old_entries["megatron/core/optimizer/optimizer.py"]["stdout"],
}
new = {
    "router": new_entries["transformer/moe/router.py"]["source"],
    "utils": new_entries["transformer/moe/moe_utils.py"]["source"],
    "schedule": new_entries["pipeline_parallel/schedules.py"]["source"],
}


def definition(source, name):
    candidates = [n for n in ast.walk(ast.parse(source))
                  if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name]
    assert len(candidates) == 1, (name, len(candidates))
    node = candidates[0]
    text = "\n".join(source.splitlines()[node.lineno - 1:node.end_lineno])
    return {"first_line": node.lineno, "last_line": node.end_lineno,
            "sha256": hashlib.sha256(text.encode()).hexdigest(), "text": text}


comparisons = []
for file, name in [
    ("router", "compute_routing_scores_for_aux_loss"),
    ("router", "apply_load_balancing_loss"),
    ("utils", "switch_load_balancing_loss_func"),
    ("utils", "MoEAuxLossAutoScaler"),
]:
    left, right = definition(old[file], name), definition(new[file], name)
    equal = left["text"] == right["text"]
    assert equal, name
    comparisons.append({"file": file, "definition": name, "text_identical": equal,
                        "old": {k: v for k, v in left.items() if k != "text"},
                        "new": {k: v for k, v in right.items() if k != "text"}})

# Check the inspected PP branches are still present in the frozen evidence.
for source in (old["schedule"], new["schedule"]):
    assert "MoEAuxLossAutoScaler.set_loss_scale(loss_scale / num_microbatches)" in source
    assert "if config.calculate_per_token_loss:" in source
assert "gradient_scaling_factor = 1.0 / data_parallel_world_size" in old["ddp"]
assert "expert_gradient_scaling_factor = 1.0 / data_parallel_world_size" in old["ddp"]
assert "self._scale = torch.tensor([1.0], dtype=torch.float, device='cuda')" in old["optimizer"]
c, d, m = Decimal("0.001"), Decimal(2), Decimal(4)
legacy_scale = c / m / d
modern_scale = (c / d) / m
assert legacy_scale == modern_scale
report = {
    "status": "SOURCE_AND_ALGEBRA_CHECK_PASS_NOT_RUNTIME_VALIDATED",
    "legacy_vendor_commit": "46db178e57ce5d48581c70ec197b1686ec234516",
    "modern_image": "sha256:912c1213ff84d82807907cf82690e6eef9ffdee1e2303c15bfeb3b6081d3f53d",
    "modern_application_baseline": "215c5c6",
    "comparisons": comparisons,
    "conditions": {
        "TP": 1, "CP": 1, "DP": 2, "EP": 2, "PP": 4,
        "dispatcher": "allgather", "router_loss": "aux_loss",
        "calculate_per_token_loss": False, "microbatches": 4,
        "legacy_optimizer_loss_scale": 1,
        "precision": "FP32, no dynamic loss scaling",
        "router_score": "softmax", "router_pre_softmax": False,
        "legacy_extra_norm_topk_prob": "false avoids a redundant renormalization; top-k softmax already sums to one",
    },
    "auxiliary_formula": {
        "g_i_j": "gradient of coefficient-free local microbatch auxiliary objective on DP rank i, microbatch j",
        "legacy": "c/(D*M) * sum_i sum_j g_i_j",
        "modern": "(c/D)/M * sum_i sum_j g_i_j",
        "legacy_coefficient": "0.001", "modern_coefficient": "0.0005",
        "effective_scale_per_rank_microbatch": str(legacy_scale),
        "token_scope": "local microbatch; TP=CP=1 yields sequence_partition_group=None; no EP/DP token-count reduction inside auxiliary loss",
        "expert_note": "auxiliary objective directly differentiates router scores, not expert weights; EDP1 does not remove router DP reduction",
    },
    "main_loss_condition": "Old PP divides each microbatch by its own supervised token count, then microbatch count and DP; modern divides by total supervised tokens. Equal counts in all microbatches make them algebraically equivalent. Use identical all-one masks and observed identical batch assignment; unequal masks need additional treatment.",
    "remaining_runtime_checks": [
        "record actual TransformerConfig, DDP configuration, optimizer type and per-forward auxiliary scale",
        "verify token/label/mask and DP sample mapping from executed inputs",
        "measure first-step losses and actual parameter updates; source equivalence is not GPU numeric equality",
    ],
    "evidence_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                        for name in ("legacy-training-entry.json", "legacy-moe-utils.json", "modern-aux-vendor.json")},
    "source_sha256": {side: {k: hashlib.sha256(v.encode()).hexdigest() for k, v in values.items()}
                      for side, values in (("legacy", old), ("modern", new))},
}
(root / "AUX-SCALING-REVIEW.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({"status": report["status"], "identical_definitions": len(comparisons),
                  "effective_scale": str(legacy_scale)}))
