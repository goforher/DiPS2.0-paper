"""Megatron topology and canonical PS ownership, without accelerator imports.

DP has Megatron semantics: world=TP*PP*DP*CP. Expert DP=TP*DP*CP/(ETP*EP).
Old ETP=TP, EP=CP=1 jobs retain tp-pp-dp rank ordering.
"""

import re
from typing import Any


def parallel_sizes(config: dict[str, Any]) -> tuple[int, int, int, int, int]:
    sizes = tuple(
        config.get(long, config.get(short, 1))
        for long, short in (
            ("tensorParallelSize", "tp"),
            ("pipelineParallelSize", "pp"),
            ("dataParallelSize", "dp"),
            ("expertParallelSize", "ep"),
            ("contextParallelSize", "cp"),
        )
    )
    if any(type(v) is not int or v not in (1, 2, 4, 8) for v in sizes):
        raise ValueError("TP, PP, DP, EP and CP must each be 1/2/4/8")
    tp, pp, dp, ep, cp = sizes
    if tp * pp * dp * cp > 8:
        raise ValueError("this node-local Worker supports TP*PP*DP*CP <= 8 GPUs")
    etp = expert_tensor_size(config)
    if (tp * dp * cp) % (etp * ep):
        raise ValueError("ETP*EP must divide TP*DP*CP (EP is not an additional GPU multiplier)")
    return sizes


def expert_tensor_size(config: dict[str, Any]) -> int:
    tp = config.get("tensorParallelSize", config.get("tp", 1))
    value = config.get("expertTensorParallelSize", config.get("etp", tp))
    if type(value) is not int or value not in (1, 2, 4, 8):
        raise ValueError("expert TP must be 1/2/4/8")
    return value


def parameter_tensor_coordinates(name: str, rank: int, config: dict[str, Any]) -> tuple[int, int]:
    if expert_index(name) is not None:
        etp = expert_tensor_size(config)
        return rank % etp, etp
    return coordinates(rank, config)[0], parallel_sizes(config)[0]


def topology(config: dict[str, Any]) -> tuple[int, int, int]:
    return parallel_sizes(config)[:3]


def rank_order(config: dict[str, Any]) -> str:
    _, _, _, ep, cp = parallel_sizes(config)
    return (
        "tp-pp-dp"
        if ep == cp == 1 and expert_tensor_size(config) == parallel_sizes(config)[0]
        else "tp-cp-ep-dp-pp"
    )


def world_size(config: dict[str, Any]) -> int:
    tp, pp, dp, _, cp = parallel_sizes(config)
    return tp * pp * dp * cp


def coordinates(rank: int, config: dict[str, Any]) -> tuple[int, int, int]:
    tp, pp, dp, ep, cp = parallel_sizes(config)
    if type(rank) is not int or not 0 <= rank < world_size(config):
        raise ValueError("rank outside Worker topology")
    if rank_order(config) == "tp-pp-dp":
        return rank % tp, (rank // tp) % pp, rank // (tp * pp)
    return rank % tp, rank // (tp * cp * dp), (rank // (tp * cp)) % dp


def expert_coordinates(rank: int, config: dict[str, Any]) -> tuple[int, int]:
    tp, pp, dp, ep, cp = parallel_sizes(config)
    if rank_order(config) == "tp-pp-dp":
        return 0, coordinates(rank, config)[2]
    etp = expert_tensor_size(config)
    inner = (rank % (tp * dp * cp)) // etp
    return inner % ep, inner // ep


def context_rank(rank: int, config: dict[str, Any]) -> int:
    tp, _, _, _, cp = parallel_sizes(config)
    return (rank // tp) % cp


def expert_index(name: str) -> int | None:
    match = re.search(r"\.mlp\.experts\.(\d+)\.", name)
    return int(match[1]) if match else None


def owns_parameter(
    name: str, rank: int, config: dict[str, Any], model: dict[str, Any], *, transfer: bool = False
) -> bool:
    _, pp, _, ep, _ = parallel_sizes(config)
    _, stage, replica = coordinates(rank, config)
    if parameter_stage(name, model.get("num_hidden_layers", 0), pp) != stage:
        return False
    expert = expert_index(name)
    if expert is None:
        return not transfer or (replica == 0 and context_rank(rank, config) == 0)
    owner, expert_replica = expert_coordinates(rank, config)
    return expert // (model["num_experts"] // ep) == owner and (not transfer or expert_replica == 0)


def transfer_ranks(config: dict[str, Any]) -> set[int]:
    # Some ranks own only experts. Dense EP>1 is rejected at model registration.
    return {
        rank
        for rank in range(world_size(config))
        if (coordinates(rank, config)[2] == 0 and context_rank(rank, config) == 0)
        or expert_coordinates(rank, config)[1] == 0
    }


def parameter_stage(name: str, layers: int, pp: int) -> int:
    from di_ps.models.qwen_layout import parameter_stage as qwen_stage

    return qwen_stage(name, layers, pp)
