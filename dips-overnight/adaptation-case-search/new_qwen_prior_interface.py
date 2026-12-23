"""Qwen3 architecture adapter; factories and paged indices are explicit injections."""

from di_ps.contracts.errors import ErrorCode, FrameworkError, failure
from di_ps.contracts.identity import Digest, JobIdentity
from di_ps.contracts.paged_index import IndexBuildRequest, IndexRecordKind
from di_ps.contracts.runtime import ValidationIssue, ValidationReport
from di_ps.contracts.training import (
    AmpMode,
    BackendContext,
    BackendLayoutDescriptor,
    DeviceKind,
    DType,
    LayoutBinding,
    LayoutRuleSet,
    LayoutTransformKind,
    LocalTensorSlice,
    MappingRuleSet,
    ModelHandle,
    ModelSpec,
    ParallelSpec,
    ParameterSchema,
    TensorSlice,
)
from di_ps.domain.digest import CanonicalCodec
from di_ps.ports.paged_index import IPagedIndexStore
from di_ps.preparation.worker_specs import canonical_parallel
from di_ps.training.adapters import LocalModelFactory
from di_ps.training.qwen3_config import ARCHITECTURE, CONFIG_VERSION, describe_qwen3_schema

_CODEC = CanonicalCodec(schemaVersion="di-ps/control-v3.3", maxDepth=32, maxBytes=16 << 20)


class Qwen3Adapter:
    def __init__(
        self,
        *,
        supportedConfigVersions: frozenset[str],
        nameMapping: MappingRuleSet,
        layoutRules: LayoutRuleSet,
        factory: LocalModelFactory,
        indices: IPagedIndexStore,
        selectedDeviceKind: DeviceKind = DeviceKind.CPU,
    ) -> None:
        if selectedDeviceKind not in (DeviceKind.CPU, DeviceKind.CUDA):
            raise failure(
                ErrorCode.CAPABILITY_UNSUPPORTED,
                "selected Qwen3 device has no verified implementation",
            )
        self.selectedDeviceKind = selectedDeviceKind
        self.supportedConfigVersions = frozenset(supportedConfigVersions)
        self.nameMapping, self.layoutRules = nameMapping, layoutRules
        self.factory, self.indices = factory, indices
        self._backend_identity: tuple[str, str] | None = None
        self._job: JobIdentity | None = None
        if self.supportedConfigVersions != frozenset((CONFIG_VERSION,)):
            raise failure(
                ErrorCode.CAPABILITY_UNSUPPORTED,
                "this adapter supports only dense-decoder-config-v2",
            )
        if (
            nameMapping.version != "qwen3-canonical-names-v1"
            or nameMapping.rules
            or nameMapping.digest != _CODEC.digest({"version": nameMapping.version, "rules": ()})
        ):
            raise failure(
                ErrorCode.INVALID_CONFIGURATION,
                "expected the registered canonical Qwen3 name mapping",
            )
        if (
            layoutRules.version != "qwen3-cpu-layout-v1"
            or layoutRules.ruleIds != ("qwen3-canonical-identity-v1",)
            or layoutRules.supportedTransforms != frozenset((LayoutTransformKind.IDENTITY,))
            or layoutRules.digest
            != _CODEC.digest(
                {
                    "version": layoutRules.version,
                    "supportedTransforms": (LayoutTransformKind.IDENTITY,),
                    "ruleIds": layoutRules.ruleIds,
                }
            )
        ):
            raise failure(
                ErrorCode.INVALID_CONFIGURATION, "expected the registered single-rank Qwen3 layout"
            )

    def validate(self, spec: ModelSpec, context: BackendContext) -> ValidationReport:
        errors: list[ValidationIssue] = []
        try:
            self.describeSchema(spec)
        except FrameworkError as exc:
            errors.append(ValidationIssue(path="model", code=exc.code.value, message=exc.message))
        precision = context.precisionPolicy
        if (
            ARCHITECTURE not in context.capabilities.architectures
            or precision.computeDtype is not DType.FLOAT32
            or precision.parameterDtype is not DType.FLOAT32
            or precision.ampMode is not AmpMode.DISABLED
            or len(context.devicePlan) != 1
            or context.devicePlan[0].deviceKind is not self.selectedDeviceKind
        ):
            errors.append(
                ValidationIssue(
                    path="context",
                    code=ErrorCode.CAPABILITY_UNSUPPORTED.value,
                    message="Qwen3 requires its selected single rank and FP32 without AMP",
                )
            )
        return ValidationReport(
            errors=tuple(errors),
            warnings=(),
            resolvedSpecDigest=None,
            requiredCapabilities=frozenset(),
        )

    def describeSchema(self, spec: ModelSpec) -> ParameterSchema:
        return describe_qwen3_schema(spec)

    def buildModel(self, spec: ModelSpec, context: BackendContext) -> ModelHandle:
        errors = self.validate(spec, context).errors
        if errors:
            raise failure(ErrorCode.CAPABILITY_UNSUPPORTED, errors[0].message)
        if context.group is None or context.rank is None or context.group.ranks != (context.rank,):
            raise failure(
                ErrorCode.DEPENDENCY_NOT_READY,
                "single owning rank must be bound to its established group",
            )
        identity = (context.backendId, context.backendVersion)
        if self._backend_identity is not None and self._backend_identity != identity:
            raise failure(
                ErrorCode.INVALID_CONFIGURATION, "adapter instance is bound to a different backend"
            )
        model = self.factory(spec, context)
        if (
            model.backendId != context.backendId
            or model.schemaDigest != self.describeSchema(spec).schemaDigest
        ):
            model.localResource.close()
            raise failure(
                ErrorCode.SCHEMA_MISMATCH, "model factory returned different schema or backend"
            )
        self._backend_identity = identity
        self._job = context.rank.workerSession.identity.job
        return model

    def mapBackendLayout(
        self, model: ModelHandle, schema: ParameterSchema, parallel: ParallelSpec
    ) -> BackendLayoutDescriptor:
        if self._backend_identity is None or self._job is None:
            raise failure(
                ErrorCode.INVALID_BACKEND_STATE, "model must be built before mapping backend layout"
            )
        if (
            model.backendId != self._backend_identity[0]
            or model.schemaDigest != schema.schemaDigest
        ):
            raise failure(ErrorCode.SCHEMA_MISMATCH, "layout model and schema differ")
        if (parallel.tensorDegree, parallel.pipelineDegree, parallel.dataDegree) != (1, 1, 1):
            raise failure(
                ErrorCode.CAPABILITY_UNSUPPORTED, "CPU reference layout supports only TP=PP=DP=1"
            )
        bindings = tuple(
            LayoutBinding(
                canonicalSlice=TensorSlice(
                    logicalName=p.logicalName,
                    offsets=tuple(0 for _ in p.shape),
                    lengths=p.shape,
                    dtype=p.canonicalDtype,
                ),
                localSlice=LocalTensorSlice(
                    workerGlobalRank=0,
                    tensorName=p.logicalName,
                    offsets=tuple(0 for _ in p.shape),
                    lengths=p.shape,
                    dtype=p.canonicalDtype,
                ),
                toCanonical=(),
                replicaGroup=None,
                exportOwner=True,
            )
            for p in schema.parameters
        )
        binding_digest = _CODEC.digest(
            {
                "schemaDigest": schema.schemaDigest,
                "backendId": self._backend_identity[0],
                "backendVersion": self._backend_identity[1],
                "parallelSpec": canonical_parallel(parallel),
            }
        )
        handle = self.indices.begin(
            IndexBuildRequest(
                buildId=f"qwen3-layout-{binding_digest[7:]}",
                job=self._job,
                recordKind=IndexRecordKind.LAYOUT_BINDING,
                bindingDigest=binding_digest,
            )
        )
        # The abstract index port does not promise a 256-entry page capacity.
        # A single bounded record is valid for every admitted positive page limit.
        for offset, binding in enumerate(bindings):
            handle = self.indices.append(handle, offset, (binding,))
        ref = self.indices.seal(handle, len(bindings))
        digest = _CODEC.digest(
            {
                "backendId": self._backend_identity[0],
                "backendVersion": self._backend_identity[1],
                "parallelSpec": canonical_parallel(parallel),
                "localBindingsRef": {
                    "formatVersion": ref.formatVersion,
                    "recordKind": ref.recordKind,
                    "indexDigest": ref.indexDigest,
                    "rootDigest": ref.rootDigest,
                    "recordCount": ref.recordCount,
                    "pageCount": ref.pageCount,
                    "canonicalBytes": ref.canonicalBytes,
                    "maxPageEntries": ref.maxPageEntries,
                    "maxPageBytes": ref.maxPageBytes,
                },
            }
        )
        return BackendLayoutDescriptor(
            backendId=self._backend_identity[0],
            backendVersion=self._backend_identity[1],
            parallelSpec=parallel,
            localBindingsRef=ref,
            layoutDigest=Digest(digest),
        )
