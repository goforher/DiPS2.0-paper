"""DRAFT, NOT EXECUTED ON GPU. Read-only runtime instrumentation for 215c5c6.

Enable through observer_site/sitecustomize.py and DIPS_MODERN_OBSERVER_DIR.
It hashes all canonical FP32 values, including actual staged TCP frames, and
checks the first real model forward against the preceding installed version.
It deliberately adds full parameter scans and synchronization: NOT a performance
measurement. It never changes a tensor, optimizer, model configuration or PS rule.
"""
from __future__ import annotations
import hashlib
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

_TLS = threading.local()
_LOCK = threading.Lock()
_STATE = {"step": 0, "version": None, "forward_seen": set(), "bindings": {}, "installed": {}}
_BLOCK = 1 << 20


def emit(kind, **data):
    root = os.environ.get("DIPS_MODERN_OBSERVER_DIR")
    if not root:
        return
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    row = dict(kind=kind, pid=os.getpid(), rank=os.environ.get("RANK"), monotonic=time.monotonic(), **data)
    with _LOCK, (path / f"observer-{os.getpid()}.jsonl").open("a") as f:
        f.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")


class Digest:
    def __init__(self, count):
        self.count = count
        self.offset = 0
        self.sha = hashlib.sha256()
        self.finite = True
        self.sum = self.square = 0.0
        self.minimum = self.maximum = None
        self.indices = sorted(set([0, count - 1] + [count * i // 8 for i in range(1, 8)]))
        self.samples = {}

    def add(self, values):
        import numpy as np
        a = np.ascontiguousarray(values, dtype="<f4").reshape(-1)
        self.sha.update(a.tobytes())
        self.finite = self.finite and bool(np.isfinite(a).all())
        if not self.finite:
            raise ValueError("observer detected nonfinite parameter values")
        b = a.astype(np.float64)
        self.sum += float(b.sum())
        self.square += float(np.sum(b * b, dtype=np.float64))
        lo, hi = float(a.min()), float(a.max())
        self.minimum = lo if self.minimum is None else min(self.minimum, lo)
        self.maximum = hi if self.maximum is None else max(self.maximum, hi)
        for i in self.indices:
            if self.offset <= i < self.offset + len(a):
                self.samples[str(i)] = float(a[i - self.offset])
        self.offset += len(a)
        if self.offset > self.count:
            raise ValueError("observer frame count overflow")

    def finish(self):
        if self.offset != self.count:
            raise ValueError(f"observer incomplete values {self.offset}/{self.count}")
        return dict(count=self.count, sha256=self.sha.hexdigest(), finite=self.finite,
                    sum64=self.sum, squaredNorm64=self.square, min=self.minimum,
                    max=self.maximum, samples=self.samples)


def array_digest(value):
    flat = value.reshape(-1)
    d = Digest(flat.size)
    for i in range(0, flat.size, _BLOCK):
        d.add(flat[i:i + _BLOCK])
    return d.finish()


def tensor_digest(value):
    import torch
    from di_ps.training.tp_run_wire import flat_segments
    if value.dtype != torch.float32:
        raise ValueError("paired observer requires actual FP32 training bindings")
    count = value.numel()
    d = Digest(count)
    for start in range(0, count, _BLOCK):
        for part in flat_segments(value.detach(), start, min(_BLOCK, count - start)):
            d.add(part.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy())
    return d.finish()


def snapshot_bindings(phase, version):
    started = time.perf_counter()
    result = {}
    for name, value in sorted(_STATE["bindings"].items()):
        result[name] = tensor_digest(value)
        emit("tensor", phase=phase, version=version, step=_STATE["step"], name=name,
             shape=list(value.shape), summary=result[name])
    emit("snapshot_end", phase=phase, version=version, step=_STATE["step"],
         tensors=len(result), elements=sum(s["count"] for s in result.values()),
         observerSeconds=time.perf_counter() - started)
    return result


def intervals(t):
    """Exact occupied element intervals without expanding the full tensor."""
    shape, stride = list(t.shape), list(t.stride())
    tail, width = len(shape), 1
    for i in range(len(shape) - 1, -1, -1):
        if stride[i] != width:
            break
        width *= shape[i]
        tail = i
    result = []
    for pos in itertools.product(*(range(n) for n in shape[:tail])):
        at = t.storage_offset() + sum(a * b for a, b in zip(pos, stride))
        result.append((at, at + width))
    return result


def check_storage_coverage(model, bindings):
    native = {}
    for name, t in model.named_parameters():
        key = t.untyped_storage().data_ptr()
        native.setdefault(key, []).extend(intervals(t))
    covered = {}
    for name, t in bindings.items():
        key = t.untyped_storage().data_ptr()
        covered.setdefault(key, []).extend(intervals(t))
    def joined(xs, allow_overlap=False):
        out = []
        for a, b in sorted(xs):
            if out and a < out[-1][1] and not allow_overlap:
                raise ValueError("canonical binding overlaps another binding")
            if out and a <= out[-1][1]:
                out[-1] = (out[-1][0], max(b, out[-1][1]))
            else:
                out.append((a, b))
        return out
    good = set(native) == set(covered) and all(joined(native[k], True) == joined(covered[k]) for k in native)
    if not good:
        raise ValueError("canonical bindings do not cover actual native parameter storage")
    emit("native_storage_coverage", passed=True, nativeParameters=sum(1 for _ in model.parameters()),
         canonicalTensors=len(bindings), storageAllocations=len(native))


class WireRecord:
    def __init__(self, names, phase, version, rank=None):
        self.queue = iter(names)
        self.phase, self.version, self.rank = phase, version, rank
        self.name = self.digest = None
        self.done = {}
        self._next()

    def _next(self):
        item = next(self.queue, None)
        if item is None:
            self.name = self.digest = None
        else:
            self.name, size = item
            self.digest = Digest(size)

    def feed(self, a):
        import numpy as np
        if a.dtype != np.dtype("<f4"):
            raise ValueError("paired actual wire frame is not FP32")
        flat = a.reshape(-1)
        offset = 0
        while offset < len(flat):
            if self.digest is None:
                raise ValueError("unexpected extra wire data")
            size = min(len(flat) - offset, self.digest.count - self.digest.offset)
            self.digest.add(flat[offset:offset + size]); offset += size
            if self.digest.offset == self.digest.count:
                summary = self.digest.finish(); self.done[self.name] = summary
                emit("tensor", phase=self.phase, version=self.version, streamRank=self.rank,
                     name=self.name, summary=summary)
                self._next()

    def finish(self):
        if self.digest is not None:
            raise ValueError("wire ended before all canonical tensors arrived")
        return self.done


def _wrap_wire_functions(module):
    if getattr(module, "_dips_observed", False):
        return
    module._dips_observed = True
    send, recv = module.send_array, module.recv_into_array
    def observed_send(sock, a, *args, **kwargs):
        record = getattr(_TLS, "wire", None)
        if record is not None:
            record.feed(a)
        return send(sock, a, *args, **kwargs)
    def observed_recv(sock, a, *args, **kwargs):
        result = recv(sock, a, *args, **kwargs)
        record = getattr(_TLS, "wire", None)
        if record is not None:
            record.feed(a)
        return result
    module.send_array, module.recv_into_array = observed_send, observed_recv


def _arm_worker(g):
    import torch
    from di_ps.training import tp_run_pipeline as pipeline
    _wrap_wire_functions(pipeline)
    original_backend, original_exchange = g["training_backend"], g["exchange"]
    manifest = _STATE["manifest"]
    emit("worker_recipe", parameterDtype=manifest["parameterDtype"], config=manifest["config"],
         tp=manifest["tp"], pp=manifest["pp"], dp=manifest["dp"], ep=manifest["ep"],
         accumulation=manifest["accumulation"], microBatchSize=manifest["microBatchSize"],
         sequenceLength=manifest["sequenceLength"], learningRate=manifest["learningRate"],
         allowTF32=manifest.get("allowTF32"), trainingFile=g["__file__"],
         sourceSha256=hashlib.sha256(Path(g["__file__"]).read_bytes()).hexdigest())
    class Backend:
        def __init__(self): self.base = original_backend()
        def __getattr__(self, key): return getattr(self.base, key)
        def build(self, *args, **kwargs):
            model = self.base.build(*args, **kwargs); _STATE["model"] = model
            def forward_pre(model, inputs):
                step = _STATE["step"]
                if step in _STATE["forward_seen"]:
                    return
                actual = snapshot_bindings("actual_first_forward", _STATE["version"])
                expected = _STATE["installed"]
                bad = [n for n in actual if n not in expected or actual[n]["sha256"] != expected[n]["sha256"]]
                passed = not bad and set(actual) == set(expected) and _STATE["version"] == step - 1
                from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
                scale = MoEAuxLossAutoScaler.main_loss_backward_scale
                emit("forward_version_check", step=step, version=_STATE["version"], passed=passed,
                     tensorCount=len(actual), mismatch=bad[:20], actualModelObject=id(model),
                     auxLossBackwardScale=None if scale is None else scale.detach().cpu().reshape(-1).tolist(),
                     calculatePerTokenLoss=model.config.calculate_per_token_loss,
                     effectiveRouterAuxCoefficient=model.config.moe_aux_loss_coeff)
                if not passed:
                    raise ValueError("actual forward bindings do not equal installed preceding PS version")
                _STATE["forward_seen"].add(step)
            model.register_forward_pre_hook(forward_pre)
            return model
        def layout(self):
            layout = self.base.layout()
            class Layout:
                def __getattr__(self, key): return getattr(layout, key)
                def bindings(self, model, *args, **kwargs):
                    bindings = layout.bindings(model, *args, **kwargs)
                    _STATE["bindings"] = bindings
                    check_storage_coverage(model, bindings)
                    expected = {n for n in manifest["tensors"] if g["owns_parameter"](n, int(os.environ["RANK"]), manifest, manifest["config"])}
                    if set(bindings) != expected:
                        raise ValueError("canonical HF binding name coverage differs")
                    emit("binding_coverage", names=sorted(bindings), expected=sorted(expected), passed=True)
                    return bindings
            return Layout()
        def begin_step(self, model, microbatches):
            _STATE["step"] += 1
            result = self.base.begin_step(model, microbatches)
            emit("begin_step", step=_STATE["step"], version=_STATE["version"], microbatches=microbatches,
                 effectiveRouterAuxCoefficient=model.config.moe_aux_loss_coeff)
            return result
    g["training_backend"] = Backend
    def exchange(manifest, bindings, rank, action, version, pool, model=None):
        if action == "upload":
            before = snapshot_bindings("optimizer_output_pre_upload", version)
            changed = sum(n not in _STATE["installed"] or d["sha256"] != _STATE["installed"][n]["sha256"] for n,d in before.items())
            emit("local_update", step=_STATE["step"], version=version, changedTensors=changed)
        names = []
        if rank in g["transfer_ranks"](manifest):
            layout = g["parameter_layout"](manifest["config"])
            tp_rank = g["coordinates"](rank, manifest)[0]
            for name, spec in manifest["tensors"].items():
                if name in bindings and g["owns_parameter"](name, rank, manifest, manifest["config"], transfer=True) and (action == "download" or tp_rank == 0 or not layout.geometry(name,spec["shape"],tp_rank,manifest["tp"])[2]):
                    names.append((name, bindings[name].numel()))
        record = WireRecord(names, "worker_upload_wire" if action == "upload" else "worker_download_wire", version, rank)
        _TLS.wire = record
        try:
            result = original_exchange(manifest, bindings, rank, action, version, pool, model=model)
        finally:
            _TLS.wire = None
        record.finish()
        if action == "download":
            _STATE["version"] = version
            _STATE["installed"] = snapshot_bindings("installed_after_download", version)
        emit("exchange_ack", action=action, version=version, result=result)
        return result
    g["exchange"] = exchange
    emit("observer_armed", role="worker", status="DRAFT_DYNAMIC_VALIDATION_PENDING")


def _arm_ps(g):
    import numpy as np
    from di_ps.training import tp_run_wire as wire
    from di_ps.weights import initial_stream
    _wrap_wire_functions(wire)
    cls = g["DistributedPS"]
    initial, aggregate, stream = cls.initialize_from_source, cls.aggregate_uploads, g["stream_cpu_array"]
    source_chunks = initial_stream.initial_chunks
    def observed_chunks(manifest, block_bytes):
        record = WireRecord([(n,math.prod(s["shape"])) for n,s in manifest["tensors"].items()],"hf_source_values",0)
        for name, offset, values in source_chunks(manifest,block_bytes):
            if name != record.name or offset != record.digest.offset:
                raise ValueError("source stream canonical ordering differs")
            record.feed(wire.from_wire(values))
            yield name,offset,values
        _STATE["source_summaries"] = record.finish()
    initial_stream.initial_chunks = observed_chunks
    def views(ps, storage):
        for name,spec in ps.manifest["tensors"].items():
            at=ps.offsets[name];size=math.prod(spec["shape"])
            yield name,storage[at:at+size]
    def snapshot(ps,storage,phase,version):
        result={}
        for name,a in views(ps,storage):
            result[name]=array_digest(a)
            emit("tensor",phase=phase,version=version,name=name,summary=result[name])
        return result
    def observed_initial(ps):
        result=initial(ps)
        current=snapshot(ps,ps.current,"ps_initial",0)
        source=_STATE["source_summaries"]
        bad=[n for n in current if current[n]["sha256"] != source[n]["sha256"]]
        emit("hf_install_check",passed=not bad,tensorCount=len(current),mismatch=bad[:20])
        if bad:raise ValueError("PS genesis differs from actual checkpoint source")
        return result
    def observed_stream(sock,view,buffer,**kwargs):
        caller=inspect.currentframe().f_back.f_locals
        name,version,rank=caller["tensor"],caller["version"],caller["rank"]
        receive=kwargs["receive"]
        record=WireRecord([(name,view.size)],"ps_received_wire" if receive else "ps_sent_wire",version,rank)
        _TLS.wire=record
        try:result=stream(sock,view,buffer,**kwargs)
        finally:_TLS.wire=None
        done=record.finish();actual=array_digest(view)
        emit("tensor",phase="ps_received_storage" if receive else "ps_sent_storage",version=version,name=name,streamRank=rank,summary=actual)
        if actual["sha256"] != done[name]["sha256"]:raise ValueError("PS storage differs from actual wire values")
        return result
    def observed_aggregate(ps,uploads,weights):
        if len(uploads)!=1 or tuple(weights)!=(1.0,) or ps.parameter_dtype!="FLOAT32" or ps.accumulator_dtype.value!="FLOAT32":
            raise ValueError("observer expected single-worker FP32 production rule")
        old=snapshot(ps,ps.current,"ps_before_aggregate",ps.version)
        candidate=snapshot(ps,uploads[0],"ps_candidate",ps.version)
        expected={}
        for name,current in views(ps,ps.current):
            at=ps.offsets[name];upload=uploads[0][at:at+len(current)];d=Digest(len(current))
            for i in range(0,len(current),_BLOCK):
                c=current[i:i+_BLOCK];u=upload[i:i+_BLOCK]
                difference=np.subtract(c,u,dtype=np.float32)
                # Mirror separately rounded weighted accumulation, then FP32 apply.
                gradient=np.add(np.zeros_like(difference),np.multiply(difference,np.float32(1)),dtype=np.float32)
                d.add(np.subtract(c,gradient,dtype=np.float32))
            expected[name]=d.finish()
            emit("tensor",phase="expected_ps_next",version=ps.version+1,name=name,summary=expected[name])
        started=time.perf_counter();result=aggregate(ps,uploads,weights);service=time.perf_counter()-started
        actual=snapshot(ps,ps.current,"ps_published_values",ps.version+1)
        bad=[n for n in actual if actual[n]["sha256"]!=expected[n]["sha256"]]
        changed=sum(old[n]["sha256"]!=actual[n]["sha256"] for n in actual)
        emit("ps_update_check",version=ps.version+1,passed=not bad,mismatch=bad[:20],changedTensors=changed,
             tensorCount=len(actual),actualProductionSeconds=service,result=result,
             rule="FP32 current - FP32(+0 + 1 * FP32(current-upload)); no clip/momentum")
        if bad:raise ValueError("production PS update differs from frozen single-worker rule")
        return result
    cls.initialize_from_source=observed_initial;cls.aggregate_uploads=observed_aggregate;g["stream_cpu_array"]=observed_stream
    emit("observer_armed",role="ps",status="DRAFT_DYNAMIC_VALIDATION_PENDING")


def install():
    if not os.environ.get("DIPS_MODERN_OBSERVER_DIR"):
        return
    def profile(frame,event,arg):
        if event!="call":return
        path=frame.f_code.co_filename.replace("\\","/")
        if frame.f_code.co_name=="_train" and path.endswith("/di_ps/training/tp_run_worker.py"):
            sys.setprofile(None)
            _STATE["manifest"]=frame.f_locals["manifest"]
            _arm_worker(frame.f_globals)
        elif frame.f_code.co_name=="run" and path.endswith("/di_ps/distributed/ps.py"):
            sys.setprofile(None)
            _arm_ps(frame.f_globals)
    sys.setprofile(profile)
