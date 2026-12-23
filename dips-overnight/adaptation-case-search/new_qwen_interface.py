"""Qwen3 Dense and MoE: one implementation, two registered model types."""

from typing import Any

from di_ps.models.adapters.api import DecoderSpec, ModelAdapter
from di_ps.models.qwen_layout import QwenLayout
from di_ps.models.qwen_runtime import QwenArchitecture


def _megatron_backend() -> Any:
    from di_ps.models.megatron_qwen import MegatronQwenBackend

    return MegatronQwenBackend()


def _adapter(kind: str) -> ModelAdapter:
    """Bind the family type once; nothing below re-reads ``config["model_type"]``."""

    def architecture(config: dict[str, Any]) -> QwenArchitecture:
        return QwenArchitecture(kind)

    def layout(config: dict[str, Any]) -> QwenLayout:
        return QwenLayout()

    def decoder(config: dict[str, Any]) -> DecoderSpec:
        # Qwen3 Dense and MoE share Q/K normalization; only the MLP is sparse.
        return DecoderSpec(moe=kind == "qwen3_moe", qkNorm=True)

    return ModelAdapter(
        modelType=kind,
        architecture=architecture,
        layout=layout,
        decoder=decoder,
        megatronBackend=_megatron_backend,
    )


QWEN3 = _adapter("qwen3")
QWEN3_MOE = _adapter("qwen3_moe")
