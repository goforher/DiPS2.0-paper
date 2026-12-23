"""Qwen3 Dense and MoE: one implementation, two registered model types."""

from typing import Any

from di_ps.models.adapters.api import (
    AttentionFacts,
    LayerPlan,
    ModelAdapter,
    ModelFacts,
    MoETopology,
    RopeScheme,
    architecture_is,
    attention_head_dim,
)
from di_ps.models.qwen_layout import QwenLayout
from di_ps.models.qwen_runtime import QwenArchitecture


def _adapter(kind: str, architectureName: str) -> ModelAdapter:
    """Bind the family type once; nothing below re-reads ``config["model_type"]``."""

    moe = kind == "qwen3_moe"

    def architecture(config: dict[str, Any]) -> QwenArchitecture:
        return QwenArchitecture(kind)

    def layout(config: dict[str, Any]) -> QwenLayout:
        return QwenLayout()

    def facts(config: dict[str, Any]) -> ModelFacts:
        # Qwen3 Dense and MoE share Q/K normalization; only the MLP is sparse.
        layers = tuple(
            LayerPlan(attention="gqa", moe=moe, rope=True)
            for _ in range(int(config.get("num_hidden_layers", 0)))
        )
        topology = (
            MoETopology(
                routedExperts=int(config.get("num_experts", 0)),
                topk=int(config.get("num_experts_per_tok", 0)),
                intermediateSize=int(config.get("moe_intermediate_size", 0)),
                auxLossCoeff=float(config.get("router_aux_loss_coef", 0.0)),
            )
            if moe
            else None
        )
        return ModelFacts(
            layers=layers,
            attention=AttentionFacts(
                kind="gqa",
                heads=int(config.get("num_attention_heads", 0)),
                kvHeads=int(config.get("num_key_value_heads", 0)),
                headDim=attention_head_dim(config),
                qkNorm=True,
            ),
            moe=topology,
            rope=RopeScheme(theta=float(config.get("rope_theta", 10000.0))),
            tiedEmbeddings=False,
            provenance={
                "attention.qkNorm": "inferred",
                "attention.headDim": "config",
            },
        )

    return ModelAdapter(
        modelType=kind,
        architecture=architecture,
        layout=layout,
        facts=facts,
        matches=architecture_is(architectureName),
    )


QWEN3 = _adapter("qwen3", "Qwen3ForCausalLM")
QWEN3_MOE = _adapter("qwen3_moe", "Qwen3MoeForCausalLM")
