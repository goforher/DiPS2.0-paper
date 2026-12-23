"""Canonical HF Qwen3 Dense/MoE names and admitted numerical semantics."""

import math
from typing import Any


class QwenArchitecture:
    def __init__(self, kind: str) -> None:
        self.kind = kind

    def parameter_shapes(self, config: dict[str, Any]) -> dict[str, tuple[int, ...]]:
        c = config
        from di_ps.training.hf_qwen3_config import _FIELDS

        extra = (
            {
                "decoder_sparse_step",
                "mlp_only_layers",
                "moe_intermediate_size",
                "norm_topk_prob",
                "num_experts",
                "num_experts_per_tok",
                "output_router_logits",
                "router_aux_loss_coef",
            }
            if self.kind == "qwen3_moe"
            else set()
        )
        if set(c) != _FIELDS | extra:
            raise ValueError("missing or unsupported Qwen configuration fields")
        if c.get("model_type") != self.kind or c.get("architectures") != [
            "Qwen3MoeForCausalLM" if self.kind == "qwen3_moe" else "Qwen3ForCausalLM"
        ]:
            raise ValueError("Qwen architecture/config mismatch")
        for key in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "max_position_embeddings",
        ):
            if type(c.get(key)) is not int or not 0 < c[key] <= 1_000_000:
                raise ValueError("invalid model dimension: " + key)
        if (
            c.get("hidden_act") != "silu"
            or c.get("attention_bias") is not False
            or c.get("attention_dropout") != 0
            or c.get("rope_scaling") is not None
            or c.get("sliding_window") is not None
            or c.get("use_sliding_window") is not False
            or c.get("tie_word_embeddings") is not False
            or c.get("torch_dtype") not in ("bfloat16", "float32")
        ):
            raise ValueError("unsupported Qwen numerical variant")
        for key in ("rms_norm_eps", "rope_theta"):
            if not isinstance(c.get(key), int | float) or not math.isfinite(c[key]) or c[key] <= 0:
                raise ValueError("invalid " + key)
        if c["num_attention_heads"] % c["num_key_value_heads"]:
            raise ValueError("Q heads must divide evenly into KV groups")
        h, d, q, k, f, v = (
            c[key]
            for key in (
                "hidden_size",
                "head_dim",
                "num_attention_heads",
                "num_key_value_heads",
                "intermediate_size",
                "vocab_size",
            )
        )
        experts = 0
        if self.kind == "qwen3_moe":
            experts = c.get("num_experts")
            topk = c.get("num_experts_per_tok")
            f = c.get("moe_intermediate_size")
            if (
                type(experts) is not int
                or not 1 <= experts <= 256
                or type(topk) is not int
                or not 1 <= topk <= experts
                or type(f) is not int
                or not 0 < f <= 1_000_000
                or c.get("decoder_sparse_step") != 1
                or c.get("mlp_only_layers") != []
                or c.get("norm_topk_prob") is not True
            ):
                raise ValueError("unsupported Qwen3 MoE expert/routing layout")
            aux = c.get("router_aux_loss_coef", 0.0)
            if (
                isinstance(aux, bool)
                or not isinstance(aux, int | float)
                or not math.isfinite(aux)
                or aux < 0
            ):
                raise ValueError("invalid router auxiliary coefficient")
        per_layer = 9 + 3 * experts if experts else 11
        if c["num_hidden_layers"] * per_layer + 3 > 65536:
            raise ValueError("runtime model parameter table exceeds budget")
        shapes = {
            "model.embed_tokens.weight": (v, h),
            "model.norm.weight": (h,),
            "lm_head.weight": (v, h),
        }
        for layer in range(c["num_hidden_layers"]):
            p = f"model.layers.{layer}."
            shapes.update(
                {
                    p + n: s
                    for n, s in (
                        ("input_layernorm.weight", (h,)),
                        ("post_attention_layernorm.weight", (h,)),
                        ("self_attn.q_proj.weight", (q * d, h)),
                        ("self_attn.k_proj.weight", (k * d, h)),
                        ("self_attn.v_proj.weight", (k * d, h)),
                        ("self_attn.o_proj.weight", (h, q * d)),
                        ("self_attn.q_norm.weight", (d,)),
                        ("self_attn.k_norm.weight", (d,)),
                    )
                }
            )
            if experts:
                shapes[p + "mlp.gate.weight"] = (experts, h)
            for prefix in (
                [p + f"mlp.experts.{e}." for e in range(experts)] if experts else [p + "mlp."]
            ):
                shapes.update(
                    {
                        prefix + "gate_proj.weight": (f, h),
                        prefix + "up_proj.weight": (f, h),
                        prefix + "down_proj.weight": (h, f),
                    }
                )
        return dict(sorted(shapes.items()))

    def validate_parallel(
        self, config: dict[str, Any], tp: int, pp: int, sequence_length: int
    ) -> None:
        if any(
            config[key] % tp
            for key in (
                "num_attention_heads",
                "num_key_value_heads",
                "hidden_size",
                "intermediate_size",
                "vocab_size",
            )
        ):
            raise ValueError("Worker TP incompatible with model")
        if sequence_length > config["max_position_embeddings"]:
            raise ValueError("Worker sequence exceeds model context")
        layers = config["num_hidden_layers"]
        if layers < pp or layers % pp:
            raise ValueError("Worker PP must divide the model layer count")

    def validate_topology(self, config: dict[str, Any], worker: dict[str, Any]) -> None:
        from di_ps.models.moe import moe_policy
        from di_ps.training.parallel_layout import expert_tensor_size, parallel_sizes

        tp, pp, _, ep, cp = parallel_sizes(worker)
        etp = expert_tensor_size(worker)
        policy = moe_policy(worker)
        if self.kind != "qwen3_moe" and (etp != tp or policy != moe_policy({})):
            raise ValueError("expert TP/backend/dispatcher settings require a MoE model")
        if self.kind == "qwen3_moe" and config["moe_intermediate_size"] % etp:
            raise ValueError("MoE intermediate size must divide expert TP")
        if policy["moeExpertBackend"] == "grouped-gemm" and (
            config["hidden_size"] % 8 or (config["moe_intermediate_size"] // etp) % 8
        ):
            raise ValueError(
                "grouped-gemm BF16 requires hidden size and per-expert-TP FFN width divisible by 8"
            )
        sequence = worker["sequenceLength"]
        self.validate_parallel(config, tp, pp, sequence)
        if ep > 1 and self.kind != "qwen3_moe":
            raise ValueError("EP requires a MoE model")
        if self.kind == "qwen3_moe" and config["num_experts"] % ep:
            raise ValueError("EP must divide the number of experts")
        if cp > 1 and sequence % (2 * cp):
            raise ValueError("CP requires sequenceLength divisible by 2*CP")
        if self.kind == "qwen3_moe" and sequence % (tp * cp):
            raise ValueError("MoE sequence parallelism requires sequenceLength divisible by TP*CP")
