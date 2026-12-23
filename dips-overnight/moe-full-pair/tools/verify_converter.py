#!/usr/bin/env python3
"""Independently invert a legacy Qwen3-MoE PS checkpoint and compare every HF value.

This is validation instrumentation, not part of the production converter.
It does not import or call the converter's mapping functions. Full tensor equality
and source coverage are required; samples or aggregate hashes are insufficient.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import time

import torch
from safetensors import safe_open


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def verify(hf, checkpoint, output, threads, hash_checkpoint=False, expert_layout="sequential"):
    start = time.monotonic()
    hf, checkpoint, output = Path(hf), Path(checkpoint), Path(output)
    assert not output.exists(), output
    torch.set_num_threads(threads)
    cfg = json.loads((hf / "config.json").read_text())
    index = json.loads((hf / "model.safetensors.index.json").read_text())["weight_map"]
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    assert isinstance(state, dict) and all(isinstance(t, torch.Tensor) for t in state.values())
    layers, hidden, experts, width = (int(cfg[k]) for k in
        ("num_hidden_layers", "hidden_size", "num_experts", "moe_intermediate_size"))
    q_heads, kv_heads, head_dim = (int(cfg[k]) for k in
        ("num_attention_heads", "num_key_value_heads", "head_dim"))
    q_per_group = q_heads // kv_heads
    assert q_heads % kv_heads == 0
    checked, touched, records = Counter(), Counter(), []
    all_equal, all_finite = True, True
    with ExitStack() as stack:
        handles = {name: stack.enter_context(safe_open(str(hf / name), framework="pt", device="cpu"))
                   for name in sorted(set(index.values()))}

        def use(key, shape):
            touched[key] += 1
            assert key in state, key
            tensor = state[key]
            assert tuple(tensor.shape) == tuple(shape), (key, tensor.shape, shape)
            return tensor

        def compare(hf_key, recovered, native_key):
            nonlocal all_equal, all_finite
            checked[hf_key] += 1
            assert checked[hf_key] == 1 and hf_key in index, hf_key
            source = handles[index[hf_key]].get_tensor(hf_key)
            assert source.shape == recovered.shape, (hf_key, source.shape, recovered.shape)
            # Promotion to FP32 is exact for BF16 source. Never compare rounded-back output.
            source32, recovered32 = source.float(), recovered.float()
            finite = bool(torch.isfinite(source32).all() and torch.isfinite(recovered32).all())
            equal = bool(torch.equal(source32, recovered32))
            max_error = 0.0 if equal else float((source32 - recovered32).abs().max())
            all_equal = all_equal and equal
            all_finite = all_finite and finite
            records.append({"canonical_key": hf_key, "native_key": native_key,
                            "shape": list(source.shape), "numel": source.numel(),
                            "source_dtype": str(source.dtype), "native_dtype": str(recovered.dtype),
                            "all_values_equal": equal, "all_finite": finite,
                            "max_abs_error": max_error})

        for canonical, native, shape in (
            ("model.embed_tokens.weight", "embedding.word_embeddings.weight", (cfg["vocab_size"], hidden)),
            ("model.norm.weight", "decoder.final_layernorm.weight", (hidden,)),
            ("lm_head.weight", "output_layer.weight", (cfg["vocab_size"], hidden)),
        ):
            compare(canonical, use(native, shape), native)
        for layer in range(layers):
            source_prefix, native_prefix = f"model.layers.{layer}.", f"decoder.layers.{layer}."
            identity = {
                "input_layernorm.weight": ("input_layernorm.weight", (hidden,)),
                "post_attention_layernorm.weight": ("pre_mlp_layernorm.weight", (hidden,)),
                "self_attn.o_proj.weight": ("self_attention.linear_proj.weight", (hidden, q_heads * head_dim)),
                "self_attn.q_norm.weight": ("self_attention.q_layernorm.weight", (head_dim,)),
                "self_attn.k_norm.weight": ("self_attention.k_layernorm.weight", (head_dim,)),
                "mlp.gate.weight": ("mlp.router.weight", (experts, hidden)),
            }
            for canonical, (native, shape) in identity.items():
                key = native_prefix + native
                compare(source_prefix + canonical, use(key, shape), key)
            key = native_prefix + "self_attention.linear_qkv.weight"
            fused = use(key, ((q_heads + 2 * kv_heads) * head_dim, hidden))
            stride = (q_per_group + 2) * head_dim
            q_rows, k_rows, v_rows = [], [], []
            for group in range(kv_heads):
                offset = group * stride
                q_rows.append(fused[offset:offset + q_per_group * head_dim])
                k_rows.append(fused[offset + q_per_group * head_dim:offset + (q_per_group + 1) * head_dim])
                v_rows.append(fused[offset + (q_per_group + 1) * head_dim:offset + stride])
            for part, rows in (("q", q_rows), ("k", k_rows), ("v", v_rows)):
                compare(source_prefix + f"self_attn.{part}_proj.weight", torch.cat(rows, dim=0), key)
            if expert_layout == "sequential":
                for expert in range(experts):
                    expert_prefix = source_prefix + f"mlp.experts.{expert}."
                    native_expert = native_prefix + f"mlp.experts.local_experts.{expert}."
                    w1_key, w2_key = native_expert + "linear_fc1.weight", native_expert + "linear_fc2.weight"
                    first = use(w1_key, (2 * width, hidden))
                    second = use(w2_key, (hidden, width))
                    compare(expert_prefix + "gate_proj.weight", first[:width], w1_key)
                    compare(expert_prefix + "up_proj.weight", first[width:], w1_key)
                    compare(expert_prefix + "down_proj.weight", second, w2_key)
            else:
                w1_key, w2_key = native_prefix + "mlp.experts.weight1", native_prefix + "mlp.experts.weight2"
                w1 = use(w1_key, (hidden, experts * 2 * width)).flatten()
                w2 = use(w2_key, (experts * width, hidden)).flatten()
                for expert in range(experts):
                    expert_prefix = source_prefix + f"mlp.experts.{expert}."
                    # Decode by explicit storage offsets rather than reusing producer reshape code.
                    start1, start2 = expert * hidden * 2 * width, expert * width * hidden
                    first = w1[start1:start1 + hidden * 2 * width].reshape(hidden, 2 * width)
                    second = w2[start2:start2 + width * hidden].reshape(width, hidden)
                    compare(expert_prefix + "gate_proj.weight", first[:, :width].T, w1_key)
                    compare(expert_prefix + "up_proj.weight", first[:, width:].T, w1_key)
                    compare(expert_prefix + "down_proj.weight", second.T, w2_key)
            print(json.dumps({"event": "verified_layer", "layer": layer,
                              "canonical_checked": len(checked)}), flush=True)
    missing, unexpected = sorted(set(index) - set(checked)), sorted(set(checked) - set(index))
    native_extra = sorted(set(state) - set(touched))
    report = {
        "status": "PASS" if all_equal and all_finite and not missing and not unexpected and not native_extra else "FAIL",
        "checkpoint": str(checkpoint.resolve()), "source": str(hf.resolve()),
        "expert_layout": expert_layout,
        "source_config_sha256": digest(hf / "config.json"),
        "source_index_sha256": digest(hf / "model.safetensors.index.json"),
        "verifier_sha256": digest(__file__),
        "checkpoint_sha256": digest(checkpoint) if hash_checkpoint else None,
        "canonical_count": len(checked), "canonical_expected": len(index),
        "native_count": len(state), "native_touched": len(touched),
        "canonical_each_checked_once": set(checked.values()) == {1},
        "native_each_decoded_once": set(touched.values()) == {1},
        "missing_canonical": missing, "unexpected_canonical": unexpected,
        "unused_native": native_extra, "all_values_equal": all_equal,
        "all_finite": all_finite, "verified_numel": sum(r["numel"] for r in records),
        "dtype_counts": dict(Counter(r["native_dtype"] for r in records)),
        "threads": torch.get_num_threads(), "wall_seconds": time.monotonic() - start,
        "canonical_results": records,
        "boundary": "Checkpoint conversion only; does not establish native forward, optimizer, or PS execution.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    assert report["status"] == "PASS", output
    print(json.dumps({"event": "verified", "status": report["status"], "output": str(output),
                      "canonical_count": len(checked), "native_count": len(state)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--hash-checkpoint", action="store_true")
    parser.add_argument("--expert-layout", choices=("sequential", "grouped"), default="sequential")
    args = parser.parse_args()
    assert args.threads > 0
    verify(args.hf, args.checkpoint, args.output, args.threads, args.hash_checkpoint,
           args.expert_layout)


if __name__ == "__main__":
    main()
