"""Explicit expert kernel and dispatch choices, independent of attention selection."""

from typing import Any


def moe_policy(config: dict[str, Any]) -> dict[str, str]:
    backend = config.get("moeExpertBackend", "sequential")
    dispatcher = config.get("moeTokenDispatcher", "allgather")
    if backend not in ("sequential", "grouped-gemm"):
        raise ValueError("moeExpertBackend must be sequential or grouped-gemm")
    if dispatcher not in ("allgather", "alltoall"):
        raise ValueError("moeTokenDispatcher must be allgather or alltoall")
    return {"moeExpertBackend": backend, "moeTokenDispatcher": dispatcher}
