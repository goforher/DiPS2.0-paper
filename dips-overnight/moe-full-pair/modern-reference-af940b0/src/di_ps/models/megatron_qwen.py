"""Pinned Megatron backend; PS imports no accelerator libraries."""

from typing import Any, cast

import torch
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.transformer.transformer_config import TransformerConfig

from di_ps.models.attention import attention_policy
from di_ps.models.runtime import architecture


def build_model(
    config: dict[str, Any],
    tp: int,
    device: int,
    *,
    recompute_layers: int = 0,
    pp: int = 1,
    pp_rank: int = 0,
    dp: int = 1,
    ep: int = 1,
    cp: int = 1,
    attention_backend: str = "local",
    etp: int | None = None,
    moe_expert_backend: str = "sequential",
    moe_token_dispatcher: str = "allgather",
) -> torch.nn.Module:
    attention_policy(attention_backend, cp)
    if (
        type(recompute_layers) is not int
        or not 0 <= recompute_layers <= config["num_hidden_layers"]
    ):
        raise ValueError("activation recompute layers must be between 0 and model layer count")
    if config["num_hidden_layers"] % pp or (
        recompute_layers and (config["num_hidden_layers"] // pp) % recompute_layers
    ):
        raise ValueError("activation recompute layers must divide model layer count")
    recompute = (
        {
            "recompute_granularity": "full",
            "recompute_method": "uniform",
            "recompute_num_layers": recompute_layers,
        }
        if recompute_layers
        else {}
    )
    moe = config.get("model_type") == "qwen3_moe"
    etp = tp if etp is None else etp
    from di_ps.models.moe import moe_policy

    moe_policy(dict(moeExpertBackend=moe_expert_backend, moeTokenDispatcher=moe_token_dispatcher))
    grouped = moe_expert_backend == "grouped-gemm"
    if grouped:
        from megatron.core.transformer.moe import grouped_gemm_util as gg

        if not gg.grouped_gemm_is_available():
            raise RuntimeError(
                "grouped-gemm requires the pinned grouped_gemm CUDA extension; no fallback"
            )
    architecture(config).validate_parallel(config, tp, pp, 1)
    extra = {}
    if moe:
        extra = dict(
            num_moe_experts=config["num_experts"],
            moe_ffn_hidden_size=config["moe_intermediate_size"],
            moe_router_topk=config["num_experts_per_tok"],
            moe_router_pre_softmax=False,
            moe_router_score_function="softmax",
            moe_router_load_balancing_type="aux_loss",
            moe_aux_loss_coeff=config.get("router_aux_loss_coef", 0.0) / dp,
            moe_token_dispatcher_type=moe_token_dispatcher,
            moe_grouped_gemm=grouped,
            moe_expert_capacity_factor=None,
        )
    conf = TransformerConfig(
        num_layers=config["num_hidden_layers"],
        hidden_size=config["hidden_size"],
        num_attention_heads=config["num_attention_heads"],
        num_query_groups=config["num_key_value_heads"],
        ffn_hidden_size=config["intermediate_size"],
        kv_channels=config["head_dim"],
        tensor_model_parallel_size=tp,
        pipeline_model_parallel_size=pp,
        expert_model_parallel_size=ep,
        expert_tensor_parallel_size=etp,
        context_parallel_size=cp,
        sequence_parallel=moe and tp > 1,
        pipeline_dtype=torch.float32,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        normalization="RMSNorm",
        qk_layernorm=True,
        layernorm_epsilon=config["rms_norm_eps"],
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        perform_initialization=False,
        use_cpu_initialization=True,
        gradient_accumulation_fusion=False,
        masked_softmax_fusion=False,
        bias_activation_fusion=False,
        bias_dropout_fusion=False,
        apply_rope_fusion=False,
        persist_layer_norm=False,
        **recompute,
        **extra,
    )
    spec = get_gpt_layer_local_spec(
        qk_layernorm=True,
        normalization="RMSNorm",
        num_experts=config["num_experts"] if moe else None,
        moe_grouped_gemm=grouped,
        moe_use_legacy_grouped_gemm=grouped,
    )
    if grouped:
        from di_ps.models.megatron_grouped_experts import BF16GroupedExperts

        spec.submodules.mlp.submodules.experts.module = BF16GroupedExperts
    if attention_backend == "transformer-engine":
        from di_ps.models.megatron_te_attention import NativeTEAttention

        # Replace only core attention: preserve Qwen Q/K norms, canonical names,
        # optimizer state and existing TP/PP/EP linear-layer implementations.
        spec.submodules.self_attention.submodules.core_attention = NativeTEAttention
    from megatron.core.transformer.torch_norm import WrappedTorchNorm
    from megatron.core.transformer.transformer_block import TransformerBlockSubmodules

    from di_ps.models.megatron_parallel import ContextAttention, SequenceRMSNorm

    if conf.sequence_parallel:
        spec.submodules.input_layernorm = SequenceRMSNorm
        spec.submodules.pre_mlp_layernorm = SequenceRMSNorm
        spec.submodules.self_attention.submodules.q_layernorm = SequenceRMSNorm
        spec.submodules.self_attention.submodules.k_layernorm = SequenceRMSNorm
    if cp > 1 and attention_backend == "local":
        spec.submodules.self_attention.submodules.core_attention = ContextAttention
    # Installing TE must not implicitly replace the final Torch RMSNorm.
    # Keep the exact legacy local norm when SP and CP are both disabled.
    spec = TransformerBlockSubmodules(
        layer_specs=[spec] * (config["num_hidden_layers"] // pp),
        layer_norm=SequenceRMSNorm if conf.sequence_parallel or cp > 1 else WrappedTorchNorm,
    )
    model = cast(
        torch.nn.Module,
        GPTModel(
            conf,
            transformer_layer_spec=spec,
            vocab_size=config["vocab_size"],
            max_sequence_length=config["max_position_embeddings"],
            share_embeddings_and_output_weights=False,
            parallel_output=True,
            pre_process=pp_rank == 0,
            post_process=pp_rank == pp - 1,
            position_embedding_type="rope",
            rotary_base=int(config["rope_theta"]),
        ).cuda(device),
    )

    if moe and etp != tp and not grouped:
        # v0.12 local expert linears otherwise fall into ordinary TP collectives
        # when ETP=EP=1. Dispatchers own expert communication, even at size one.
        for module in model.modules():
            if getattr(module, "is_expert", False) and hasattr(module, "explicit_expert_comm"):
                module.explicit_expert_comm = True
    return model


class MegatronQwenBackend:
    def build(self, config: dict[str, Any], tp: int, device: int, **kwargs: Any) -> Any:
        return build_model(config, tp, device, **kwargs)

    def layout(self):
        from di_ps.models.qwen_layout import QwenLayout

        return QwenLayout()

    def begin_step(self, model: Any, microbatches: int) -> None:
        if model.config.num_moe_experts is None:
            return
        from megatron.core.transformer.moe.moe_utils import (
            MoEAuxLossAutoScaler,
            clear_aux_losses_tracker,
        )

        clear_aux_losses_tracker()
        # Match the pinned PP schedule: it updates a one-element tensor in place.
        # A scalar initializes incompatible storage and fails on the first PP forward.
        MoEAuxLossAutoScaler.set_loss_scale(
            torch.full((1,), 1.0 / microbatches, device=next(model.parameters()).device)
        )

    def step_metrics(self, model: Any, microbatches: int) -> dict[str, float]:
        if model.config.num_moe_experts is None:
            return {}
        from megatron.core import parallel_state

        tracker = parallel_state.get_moe_layer_wise_logging_tracker()
        value = torch.zeros((), device=next(model.parameters()).device)
        if "load_balancing_loss" in tracker:
            value.copy_(tracker["load_balancing_loss"]["values"].sum() / microbatches)
        if parallel_state.get_pipeline_model_parallel_world_size() > 1:
            torch.distributed.all_reduce(
                value, group=parallel_state.get_pipeline_model_parallel_group()
            )
        if parallel_state.get_tensor_and_context_parallel_world_size() > 1:
            torch.distributed.all_reduce(
                value, group=parallel_state.get_tensor_and_context_parallel_group()
            )
        if parallel_state.get_data_parallel_world_size() > 1:
            torch.distributed.all_reduce(value, group=parallel_state.get_data_parallel_group())
        # Coefficient was divided by DP at construction; this yields the DP mean.
        return {"routerAuxLoss": float(value) * model.config.moe_aux_loss_coeff}
