"""Runtime extension points, independent of Torch, Megatron and the PS transport.

The sealed reference-contract adapters remain separate. These interfaces serve
independent Master/PS/Worker services and their canonical parameter stream.
"""

from collections.abc import Sequence
from typing import Any, Protocol


class ModelArchitecture(Protocol):
    def validate_topology(self, config: dict[str, Any], worker: dict[str, Any]) -> None: ...
    def parameter_shapes(self, config: dict[str, Any]) -> dict[str, tuple[int, ...]]: ...
    def validate_parallel(
        self, config: dict[str, Any], tp: int, pp: int, sequence_length: int
    ) -> None: ...


class ParameterLayout(Protocol):
    def geometry(
        self, name: str, shape: Sequence[int], rank: int, tp: int
    ) -> tuple[tuple[int, ...], tuple[slice, ...], bool]: ...
    def stage(self, name: str, layers: int, pp: int) -> int: ...
    def bindings(
        self,
        model: Any,
        config: dict[str, Any],
        tp: int,
        pp: int,
        pp_rank: int,
        ep: int = 1,
        ep_rank: int = 0,
        etp: int | None = None,
        moe_expert_backend: str = "sequential",
    ) -> dict[str, Any]: ...


class TrainingBackend(Protocol):
    def build(
        self,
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
    ) -> Any: ...
    def layout(self) -> ParameterLayout: ...
    def begin_step(self, model: Any, microbatches: int) -> None: ...
    def step_metrics(self, model: Any, microbatches: int) -> dict[str, float]: ...


def architecture(config: dict[str, Any]) -> ModelArchitecture:
    from di_ps.models.qwen_runtime import QwenArchitecture

    kind = config.get("model_type", "qwen3")
    if kind not in ("qwen3", "qwen3_moe"):
        raise ValueError("unsupported model architecture: " + str(kind))
    return QwenArchitecture(kind)


def parameter_layout(config: dict[str, Any]) -> ParameterLayout:
    architecture(config)  # Reject unknown families before interpreting tensor names.
    from di_ps.models.qwen_layout import QwenLayout

    return QwenLayout()


def training_backend(name: str = "megatron") -> TrainingBackend:
    if name != "megatron":
        raise ValueError("unsupported training backend: " + name)
    from di_ps.models.megatron_qwen import MegatronQwenBackend

    return MegatronQwenBackend()
