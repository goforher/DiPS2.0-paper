"""Content-pinned local Qwen3 directories, shared by HF and converted legacy weights."""

import hashlib
import json
import os
import stat
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from di_ps.contracts.errors import ErrorCode, failure
from di_ps.contracts.identity import Digest
from di_ps.contracts.training import DType, ModelSpec
from di_ps.contracts.weights import ResolvedWeightSource, WeightConversionPolicy, WeightSourceSpec
from di_ps.rpc.json_codec import decode_json, integer, object_fields, string
from di_ps.training.hf_qwen3_config import import_qwen3_model_spec
from di_ps.training.qwen3_config import describe_qwen3_schema
from di_ps.weights.safetensors import FORMAT, HFSafetensorsResolver, PinnedWeightFile

LOCK_NAME = "di-ps-weights.lock.json"
LOCK_FORMAT = "di-ps/local-qwen3-weights-v1"


def _read_small(path: Path, maxBytes: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= maxBytes:
            raise failure(ErrorCode.PAYLOAD_TOO_LARGE, "model metadata file exceeds its budget")
        raw = stream.read(maxBytes + 1)
        if len(raw) > maxBytes:
            raise failure(ErrorCode.PAYLOAD_TOO_LARGE, "model metadata grew beyond its budget")
        return raw


def _digest(path: Path, maxBytes: int | None = None) -> str:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or (maxBytes is not None and info.st_size > maxBytes):
            raise failure(ErrorCode.PAYLOAD_TOO_LARGE, "model file type or size exceeds budget")
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _revision(config: str, tokenizer: str, files: tuple[PinnedWeightFile, ...]) -> str:
    projection = [config, tokenizer, [[f.name, f.sizeBytes, f.sha256] for f in files]]
    return (
        "sha256:"
        + hashlib.sha256(json.dumps(projection, separators=(",", ":")).encode()).hexdigest()
    )


@dataclass(frozen=True)
class LocalQwen3Weights:
    model: ModelSpec
    source: WeightSourceSpec
    resolver: HFSafetensorsResolver
    resolved: ResolvedWeightSource


@dataclass(frozen=True)
class RuntimeHFWeights:
    config: dict[str, Any]
    source: WeightSourceSpec
    resolver: HFSafetensorsResolver
    resolved: ResolvedWeightSource
    tokenizer_sha256: str


def open_runtime_weights(root: Path, *, verifyPayload: bool = False) -> RuntimeHFWeights:
    """Open pinned weights; explicit metadata mode does not verify or read tensor payloads.

    The caller may use ``resolved`` directly instead of resolving a second time.
    Metadata mode is for the local training loader; canonical ChunkReader rejects it.
    """
    root = root.resolve(strict=True)
    obj = object_fields(
        decode_json(_read_small(root / LOCK_NAME, 1 << 20), max_bytes=1 << 20, max_depth=8),
        frozenset(("formatVersion", "revision", "configSha256", "tokenizerSha256", "files")),
    )
    if obj["formatVersion"] != LOCK_FORMAT or not isinstance(obj["files"], tuple):
        raise failure(ErrorCode.INCOMPATIBLE_STATE, "invalid local weight lock")
    files = []
    for item in obj["files"]:
        entry = object_fields(item, frozenset(("name", "sizeBytes", "sha256")))
        files.append(
            PinnedWeightFile(
                string(entry["name"]),
                integer(entry["sizeBytes"], positive=True),
                string(entry["sha256"]),
            )
        )
    pinned = tuple(files)
    config_sha, tokenizer_sha = string(obj["configSha256"]), string(obj["tokenizerSha256"])
    config_raw = _read_small(root / "config.json", 65536)
    if (
        hashlib.sha256(config_raw).hexdigest() != config_sha
        or _digest(root / "tokenizer.json", 64 << 20) != tokenizer_sha
    ):
        raise failure(ErrorCode.CHECKSUM_MISMATCH, "local config/tokenizer changed")
    revision = _revision(config_sha, tokenizer_sha, pinned)
    if revision != obj["revision"]:
        raise failure(ErrorCode.CHECKSUM_MISMATCH, "local weight lock revision differs")
    resolver = HFSafetensorsResolver(
        root=root,
        repository="local-qwen3",
        revision=revision,
        files=pinned,
        sourceKind="CUSTOM",
        verifyPayload=verifyPayload,
    )
    source = WeightSourceSpec(
        kind="CUSTOM",
        location="local-qwen3",
        revision=revision,
        credentialRef=None,
        format=FORMAT,
        expectedDigest=None,
        conversionPolicy=WeightConversionPolicy(
            allowedDtypeCasts=frozenset(((DType.BFLOAT16, DType.FLOAT32),)),
            nameMap={},
            allowedExtraNames=frozenset(),
            missingParameterInitializers={},
        ),
    )
    resolved = resolver.resolve(source)
    from di_ps.models.runtime import architecture

    config = json.loads(config_raw)
    expected = architecture(config).parameter_shapes(config)
    actual = {name: loc.storedShape for f in resolved.files for name, loc in f.tensorIndex.items()}
    if actual != expected:
        raise failure(
            ErrorCode.SCHEMA_MISMATCH,
            "local weights have missing/extra parameters or incompatible shapes",
        )
    return RuntimeHFWeights(
        config,
        replace(source, expectedDigest=resolved.contentDigest),
        resolver,
        resolved,
        tokenizer_sha,
    )


def open_local_weights(root: Path, *, verifyPayload: bool = True) -> LocalQwen3Weights:
    """Legacy dense reference API; runtime MoE consumers use open_runtime_weights."""
    value = open_runtime_weights(root, verifyPayload=verifyPayload)
    model = import_qwen3_model_spec(
        (root / "config.json").read_bytes(),
        tokenizerDigest=Digest("sha256:" + value.tokenizer_sha256),
        seed=20260918,
    )
    # The sealed dense schema is deliberately not extended with runtime MoE semantics.
    describe_qwen3_schema(model)
    return LocalQwen3Weights(model, value.source, value.resolver, value.resolved)


def pin_local_weights(root: Path) -> LocalQwen3Weights:
    result = _pin_weights(root, runtime=False)
    assert isinstance(result, LocalQwen3Weights)
    return result


def pin_runtime_weights(root: Path) -> RuntimeHFWeights:
    """Hash an unpinned source once; an existing lock only needs metadata checks."""
    result = _pin_weights(root, runtime=True)
    assert isinstance(result, RuntimeHFWeights)
    return result


def _pin_weights(root: Path, *, runtime: bool) -> LocalQwen3Weights | RuntimeHFWeights:
    """Create once, verify every byte before making the lock visible. Never overwrite a lock."""
    root = root.resolve(strict=True)
    lock = root / LOCK_NAME
    if lock.exists():
        return open_runtime_weights(root) if runtime else open_local_weights(root)
    config, tokenizer = (
        _digest(root / "config.json", 65536),
        _digest(root / "tokenizer.json", 64 << 20),
    )
    files = tuple(
        PinnedWeightFile(p.name, p.stat().st_size, _digest(p))
        for p in sorted(root.glob("*.safetensors"))
    )
    if not files:
        raise failure(ErrorCode.OBJECT_NOT_FOUND, "no safetensors weights in model directory")
    value = {
        "formatVersion": LOCK_FORMAT,
        "revision": _revision(config, tokenizer, files),
        "configSha256": config,
        "tokenizerSha256": tokenizer,
        "files": [{"name": f.name, "sizeBytes": f.sizeBytes, "sha256": f.sha256} for f in files],
    }
    # O_EXCL prevents replacing an administrator's pinned source. Remove only our own
    # incomplete lock on validation failure; model files are never modified.
    with lock.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
    try:
        return open_runtime_weights(root) if runtime else open_local_weights(root)
    except BaseException:
        lock.unlink()
        raise
