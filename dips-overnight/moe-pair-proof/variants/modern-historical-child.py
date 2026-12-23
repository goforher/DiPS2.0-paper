"""Qwen parameter ownership and native Megatron views, separate from transport."""

import re
from collections.abc import Sequence
from typing import Any


def geometry(
    name: str, shape: Sequence[int], rank: int, tp: int
) -> tuple[tuple[int, ...], tuple[slice, ...], bool]:
    axis = None
    if name in ("model.embed_tokens.weight", "lm_head.weight") or any(
        term in name
        for term in (
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "gate_proj.weight",
            "up_proj.weight",
        )
    ):
        axis = 0
    elif name.endswith(("o_proj.weight", "down_proj.weight")):
        axis = 1
    local = list(shape)
    selection = [slice(None)] * len(shape)
    if axis is not None:
        if shape[axis] % tp:
            raise ValueError("tensor parallel partition is not divisible")
        width = shape[axis] // tp
        local[axis] = width
        selection[axis] = slice(rank * width, (rank + 1) * width)
    return tuple(local), tuple(selection), axis is None


def parameter_stage(name: str, layers: int, pp: int) -> int:
    if pp == 1:
        return 0
    if type(layers) is not int or layers < pp or layers % pp:
        raise ValueError("model layer count must be divisible by PP")
    if name == "model.embed_tokens.weight":
        return 0
    if name in ("model.norm.weight", "lm_head.weight"):
        return pp - 1
    match = re.match(r"^model\.layers\.(\d+)\.", name)
    if match and int(match[1]) < layers:
        return int(match[1]) // (layers // pp)
    raise ValueError("unrecognized pipeline parameter: " + name)


def native_bindings(
    model: Any,
    config: dict[str, Any],
    tp: int,
    pp: int = 1,
    pp_rank: int = 0,
    ep: int = 1,
    ep_rank: int = 0,
    etp: int | None = None,
    moe_expert_backend: str = "sequential",
) -> dict[str, Any]:
    # Transfer views share parameter storage but never belong to the autograd graph.
    values = {name: value.detach() for name, value in model.named_parameters()}
    moe = config.get("model_type") == "qwen3_moe"
    direct = {
        "model.embed_tokens.weight": "embedding.word_embeddings.weight",
        "model.norm.weight": "decoder.final_layernorm.weight",
        "lm_head.weight": "output_layer.weight",
    }
    bindings: dict[str, Any] = {}
    for local_layer in range(config["num_hidden_layers"] // pp):
        layer = pp_rank * (config["num_hidden_layers"] // pp) + local_layer
        hf, native = f"model.layers.{layer}.", f"decoder.layers.{local_layer}."
        for source, target in (
            ("input_layernorm.weight", "input_layernorm.weight"),
            ("post_attention_layernorm.weight", "pre_mlp_layernorm.weight"),
            ("self_attn.o_proj.weight", "self_attention.linear_proj.weight"),
            ("self_attn.q_norm.weight", "self_attention.q_layernorm.weight"),
            ("self_attn.k_norm.weight", "self_attention.k_layernorm.weight"),
        ):
            direct[hf + source] = native + target
        qkv = values[native + "self_attention.linear_qkv.weight"]
        groups = config["num_key_value_heads"] // tp
        head = config["head_dim"]
        qrows = config["num_attention_heads"] // config["num_key_value_heads"] * head
        view = qkv.view(groups, qrows + 2 * head, config["hidden_size"])
        for key, lo, hi in (
            ("q", 0, qrows),
            ("k", qrows, qrows + head),
            ("v", qrows + head, qrows + 2 * head),
        ):
            bindings[hf + f"self_attn.{key}_proj.weight"] = view[:, lo:hi, :]
        if moe:
            direct[hf + "mlp.gate.weight"] = native + "mlp.router.weight"
            for local_expert in range(config["num_experts"] // ep):
                expert = ep_rank * (config["num_experts"] // ep) + local_expert
                canonical = hf + f"mlp.experts.{expert}."
                local = native + f"mlp.experts.local_experts.{local_expert}."
                if moe_expert_backend == "grouped-gemm":
                    count = config["num_experts"] // ep
                    hidden = config["hidden_size"]
                    w1 = values[native + "mlp.experts.impl.weight1"].view(count, hidden, -1)
                    w2 = values[native + "mlp.experts.impl.weight2"].view(count, -1, hidden)
                    gate, up = w1[local_expert].transpose(0, 1).chunk(2, dim=0)
                    bindings[canonical + "down_proj.weight"] = w2[local_expert].transpose(0, 1)
                else:
                    gate, up = values[local + "linear_fc1.weight"].chunk(2, dim=0)
                    direct[canonical + "down_proj.weight"] = local + "linear_fc2.weight"
                bindings[canonical + "gate_proj.weight"] = gate
                bindings[canonical + "up_proj.weight"] = up
        else:
            direct[hf + "mlp.down_proj.weight"] = native + "mlp.linear_fc2.weight"
            gate, up = values[native + "mlp.linear_fc1.weight"].chunk(2, dim=0)
            bindings[hf + "mlp.gate_proj.weight"] = gate
            bindings[hf + "mlp.up_proj.weight"] = up
    bindings.update({key: values[name] for key, name in direct.items() if name in values})
    return bindings


class QwenLayout:
    geometry = staticmethod(geometry)
    stage = staticmethod(parameter_stage)
    bindings = staticmethod(native_bindings)
