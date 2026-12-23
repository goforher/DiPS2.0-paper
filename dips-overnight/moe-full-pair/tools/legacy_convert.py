#!/usr/bin/env python3
"""Convert a complete Qwen3-MoE HF checkpoint to the legacy PS flat dictionary.

No model construction, training, or remote access. QKV grouping follows vendor
Megatron 46db178e tools/checkpoint/loader_llama_mistral.py:331-346. Sequential
experts are the default and supported by the unmodified 251747b exchange path.
Optional grouped storage follows b2406ee get_send/recover_state_ep_using_grouped_mlp:
physical weight1 is [E,H,2F] viewed as [H,E*2F], NOT a column concatenation.
Verification belongs to the separate verify_converter.py, not this converter.
"""

import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def geometry(config):
    assert config["model_type"] == "qwen3_moe", config["model_type"]
    assert not config.get("tie_word_embeddings", False)
    assert not config.get("attention_bias", False)
    assert config.get("decoder_sparse_step", 1) == 1
    assert not config.get("mlp_only_layers", [])
    result = {name: int(config[key]) for name, key in {
        "layers": "num_hidden_layers", "hidden": "hidden_size",
        "q_heads": "num_attention_heads", "kv_heads": "num_key_value_heads",
        "head_dim": "head_dim", "experts": "num_experts",
        "expert_ffn": "moe_intermediate_size", "vocab": "vocab_size",
    }.items()}
    assert all(value > 0 for value in result.values())
    assert result["q_heads"] % result["kv_heads"] == 0
    return result


def expected_keys(g):
    keys = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
    for layer in range(g["layers"]):
        prefix = f"model.layers.{layer}."
        keys.update(prefix + name for name in (
            "input_layernorm.weight", "post_attention_layernorm.weight",
            "self_attn.q_proj.weight", "self_attn.k_proj.weight",
            "self_attn.v_proj.weight", "self_attn.o_proj.weight",
            "self_attn.q_norm.weight", "self_attn.k_norm.weight", "mlp.gate.weight"))
        keys.update(prefix + f"mlp.experts.{expert}.{part}_proj.weight"
                    for expert in range(g["experts"]) for part in ("gate", "up", "down"))
    return keys


def convert(source_dir, output, dtype, revision=None, threads=8, expert_layout="sequential"):
    assert threads > 0
    assert expert_layout in ("sequential", "grouped")
    torch.set_num_threads(threads)
    source_dir, output = Path(source_dir), Path(output)
    config_path = source_dir / "config.json"
    index_path = source_dir / "model.safetensors.index.json"
    config = json.loads(config_path.read_text())
    g = geometry(config)
    weight_map = json.loads(index_path.read_text())["weight_map"]
    expected = expected_keys(g)
    assert set(weight_map) == expected, {
        "missing": sorted(expected - set(weight_map)),
        "unexpected": sorted(set(weight_map) - expected)}
    temporary = output.with_name(output.name + ".partial")
    manifest_path = output.with_name(output.name + ".manifest.json")
    assert not output.exists() and not temporary.exists() and not manifest_path.exists()
    output.parent.mkdir(parents=True, exist_ok=True)
    counts, consumed, native = Counter(), {}, {}
    h, d, q, k, e, f = (g[x] for x in
                         ("hidden", "head_dim", "q_heads", "kv_heads", "experts", "expert_ffn"))
    with ExitStack() as stack:
        handles = {}
        for shard in sorted(set(weight_map.values())):
            handles[shard] = stack.enter_context(safe_open(str(source_dir / shard),
                                                          framework="pt", device="cpu"))
        actual = {}
        for shard, handle in handles.items():
            for key in handle.keys():
                assert key not in actual, f"Duplicate tensor across shards: {key}"
                actual[key] = shard
        assert actual == weight_map, "Safetensors key ownership disagrees with index"

        def take(key, shape, target, layout):
            counts[key] += 1
            assert counts[key] == 1, key
            tensor = handles[weight_map[key]].get_tensor(key)
            assert tuple(tensor.shape) == tuple(shape), (key, tensor.shape, shape)
            assert tensor.dtype in (torch.bfloat16, torch.float16, torch.float32)
            # This study permits exact promotion, not a lossy precision change.
            assert dtype == torch.float32 or tensor.dtype == dtype, (key, tensor.dtype, dtype)
            consumed[key] = {"source_shard": weight_map[key], "shape": list(shape),
                             "source_dtype": str(tensor.dtype), "native_key": target,
                             "layout": layout, "numel": tensor.numel()}
            return tensor.to(dtype=dtype, copy=True).contiguous()

        def direct(key, target, shape):
            native[target] = take(key, shape, target, "identity")

        direct("model.embed_tokens.weight", "embedding.word_embeddings.weight", (g["vocab"], h))
        direct("model.norm.weight", "decoder.final_layernorm.weight", (h,))
        direct("lm_head.weight", "output_layer.weight", (g["vocab"], h))
        for layer in range(g["layers"]):
            hf, old = f"model.layers.{layer}.", f"decoder.layers.{layer}."
            for suffix, target, shape in (
                ("input_layernorm.weight", "input_layernorm.weight", (h,)),
                ("post_attention_layernorm.weight", "pre_mlp_layernorm.weight", (h,)),
                ("self_attn.o_proj.weight", "self_attention.linear_proj.weight", (h, q * d)),
                ("self_attn.q_norm.weight", "self_attention.q_layernorm.weight", (d,)),
                ("self_attn.k_norm.weight", "self_attention.k_layernorm.weight", (d,)),
                ("mlp.gate.weight", "mlp.router.weight", (e, h)),
            ):
                direct(hf + suffix, old + target, shape)
            target = old + "self_attention.linear_qkv.weight"
            qkv = [take(hf + f"self_attn.{part}_proj.weight", (heads * d, h),
                        target, "GQA groups: Q heads, K head, V head").reshape(k, heads * d // k, h)
                   for part, heads in (("q", q), ("k", k), ("v", k))]
            native[target] = torch.cat(qkv, dim=1).reshape((q + 2 * k) * d, h).contiguous()
            del qkv
            if expert_layout == "sequential":
                for expert in range(e):
                    prefix = hf + f"mlp.experts.{expert}."
                    target = old + f"mlp.experts.local_experts.{expert}."
                    w1_key, w2_key = target + "linear_fc1.weight", target + "linear_fc2.weight"
                    native[w1_key] = torch.cat((
                        take(prefix + "gate_proj.weight", (f, h), w1_key, "rows[:F]"),
                        take(prefix + "up_proj.weight", (f, h), w1_key, "rows[F:]")), dim=0)
                    native[w2_key] = take(prefix + "down_proj.weight", (h, f), w2_key, "identity")
            else:
                w1_key, w2_key = old + "mlp.experts.weight1", old + "mlp.experts.weight2"
                weight1 = torch.empty((e, h, 2 * f), dtype=dtype)
                weight2 = torch.empty((e, f, h), dtype=dtype)
                for expert in range(e):
                    prefix = hf + f"mlp.experts.{expert}."
                    weight1[expert, :, :f].copy_(take(prefix + "gate_proj.weight", (f, h),
                        w1_key, f"view[E,H,2F][{expert},:,:F].T").T)
                    weight1[expert, :, f:].copy_(take(prefix + "up_proj.weight", (f, h),
                        w1_key, f"view[E,H,2F][{expert},:,F:].T").T)
                    weight2[expert].copy_(take(prefix + "down_proj.weight", (h, f),
                        w2_key, f"view[E,F,H][{expert}].T").T)
                native[w1_key] = weight1.view(h, e * 2 * f)
                native[w2_key] = weight2.view(e * f, h)
            print(json.dumps({"event": "converted_layer", "layer": layer,
                              "canonical_consumed": len(consumed)}), flush=True)
        assert set(counts) == expected and set(counts.values()) == {1}
        assert len(native) == (7 + (2 * e if expert_layout == "sequential" else 2)) * g["layers"] + 3
        torch.save(native, temporary)
    temporary.rename(output)
    manifest = {
        "format": "legacy-PS-flat-state-dict", "source": str(source_dir.resolve()),
        "output": str(output.resolve()), "hf_revision": revision,
        "source_config_sha256": sha256(config_path), "source_index_sha256": sha256(index_path),
        "converter_sha256": sha256(__file__), "geometry": g, "output_dtype": str(dtype),
        "expert_layout": expert_layout,
        "threads": torch.get_num_threads(),
        "canonical_key_count": len(consumed), "canonical_consumption": consumed,
        "native_key_count": len(native),
        "native_tensors": {key: {"shape": list(t.shape), "dtype": str(t.dtype),
                                   "numel": t.numel()} for key, t in native.items()},
        "output_tensor_bytes": sum(t.numel() * t.element_size() for t in native.values()),
        "input_shards": {name: (source_dir / name).stat().st_size for name in handles},
        "numerical_verification": "pending independent verify_converter.py",
        "basis": {"qkv": "46db178e tools/checkpoint/loader_llama_mistral.py:331-346",
                  "experts": ("251747b sequential EP exchange; native linear_fc1=[gate;up]" if expert_layout == "sequential"
                              else "b2406ee 3dps/param_server/client/megatron_send_recv.py:413-452,652-694"),
                  "container": "b2406ee 3dps/param_server/common/initialize.py:15-44"},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"event": "saved", "output": str(output), "manifest": str(manifest_path),
                      "tensor_bytes": manifest["output_tensor_bytes"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--hf-revision")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--expert-layout", choices=("sequential", "grouped"), default="sequential")
    args = parser.parse_args()
    convert(args.hf, args.output, getattr(torch, args.dtype), args.hf_revision,
            args.threads, args.expert_layout)


if __name__ == "__main__":
    main()
