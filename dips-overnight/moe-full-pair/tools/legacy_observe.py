"""DRAFT observation hooks; no model math, routing, or optimizer correction.

Every hash covers all bytes of one FP32 tensor. Full device-to-host copies and
CPU hashing materially perturb time; these runs cannot supply throughput data.
"""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import threading
import time

import torch

ROOT = Path(os.environ.get('DIPS_OBSERVATIONS', '/output/observations'))
LOCK = threading.Lock()
installed = -1
models = []
last_installed = {}
forward_seen = set()
bound = False


def write(role, event, **fields):
    ROOT.mkdir(parents=True, exist_ok=True)
    row = dict(event=event, wall_time=time.time(), monotonic=time.monotonic(), **fields)
    with LOCK, (ROOT / (role + '.jsonl')).open('a') as stream:
        stream.write(json.dumps(row, allow_nan=False) + '\n')


def tensor_record(tensor):
    assert tensor.dtype == torch.float32, tensor.dtype
    host = tensor.detach().to('cpu').contiguous()
    return dict(shape=list(host.shape), dtype=str(host.dtype), numel=host.numel(),
                sha256=hashlib.sha256(memoryview(host.numpy()).cast('B')).hexdigest(),
                all_finite=bool(torch.isfinite(host).all()))


def state_record(state):
    return {key: tensor_record(value) for key, value in state.items()
            if isinstance(value, torch.Tensor) and not key.endswith('_extra_state')}


def rank_info():
    from megatron.core import parallel_state as p
    return dict(rank=torch.distributed.get_rank(), dp=p.get_data_parallel_rank(),
                pp=p.get_pipeline_model_parallel_rank(), ep=p.get_expert_model_parallel_rank(),
                tp=p.get_tensor_model_parallel_rank(), edp=p.get_expert_data_parallel_rank())


def global_key(model, name):
    from megatron.core import parallel_state as p
    parts = name.split('.')
    if name.startswith('decoder.layers.'):
        parts[2] = str(int(parts[2]) + model.first_layer)
        if '.mlp.experts.local_experts.' in name:
            parts[6] = str(int(parts[6]) + p.get_expert_model_parallel_rank()
                           * model.config.num_moe_experts // p.get_expert_model_parallel_world_size())
    return '.'.join(parts)


def optimizer_parameters(optimizer):
    if hasattr(optimizer, 'chained_optimizers'):
        return [p for child in optimizer.chained_optimizers for p in optimizer_parameters(child)]
    inner = getattr(optimizer, 'optimizer', optimizer)
    return [p for group in inner.param_groups for p in group['params']]


def worker_snapshot(stage, version, optimizer=None, initial=False):
    from megatron.core import parallel_state as p
    info = rank_info()
    torch.cuda.synchronize()
    tensors, bindings = {}, {}
    owned = {id(t) for t in optimizer_parameters(optimizer)} if optimizer is not None else None
    for model in models:
        for name, value in model.named_parameters():
            key = global_key(model, name)
            assert key not in tensors
            tensors[key] = tensor_record(value)
            owner_name, attr = name.rsplit('.', 1)
            owner = model.get_submodule(owner_name)
            bindings[key] = dict(local_key=name, requires_grad=value.requires_grad,
                actual_module_binding=getattr(owner, attr) is value,
                optimizer_owned=(id(value) in owned) if owned is not None else None,
                data_ptr=value.data_ptr(), module=type(owner).__name__)
    assert all(r['all_finite'] for r in tensors.values())
    assert all(b['requires_grad'] and b['actual_module_binding'] for b in bindings.values())
    if owned is not None: assert all(b['optimizer_owned'] for b in bindings.values())
    if initial:
        reference = torch.load('/inputs/init.pt', map_location='cpu', weights_only=True, mmap=True)
        expected = set()
        for key in reference:
            parts = key.split('.')
            if key.startswith('decoder.layers.'):
                if not models[0].first_layer <= int(parts[2]) < models[0].last_layer: continue
                if '.mlp.experts.local_experts.' in key:
                    n = models[0].config.num_moe_experts // p.get_expert_model_parallel_world_size()
                    if not info['ep'] * n <= int(parts[6]) < (info['ep'] + 1) * n: continue
            elif key.startswith('embedding.') and info['pp'] != 0: continue
            elif (key.startswith('output_layer.') or key.startswith('decoder.final_layernorm.')) and info['pp'] != 3: continue
            expected.add(key)
        missing, extra = sorted(expected - tensors.keys()), sorted(tensors.keys() - expected)
        mismatches = [key for key in sorted(expected & tensors.keys())
                      if tensor_record(reference[key])['sha256'] != tensors[key]['sha256']]
        write(f'worker-rank{info["rank"]}', 'initial_binding_check', **info,
              expected=len(expected), observed=len(tensors), missing=missing, extra=extra,
              value_mismatches=mismatches, optimizer_bound=True)
        assert not missing and not extra and not mismatches
        del reference
    write(f'worker-rank{info["rank"]}', stage, **info, version=version,
          tensors=tensors, bindings=bindings)
    return tensors


def install_worker():
    """Call after raw parent param_server has installed its production wrappers."""
    import zmq
    from param_server.client import megatron_send_recv as exchange
    from param_server.client.client import client
    original_recover = exchange.recover_local_state
    original_export = exchange.get_send_state_dict
    original_send = zmq.Socket.send_multipart

    def on_forward(module, args):
        token = (id(module), installed)
        if token in forward_seen: return
        forward_seen.add(token)
        actual = worker_snapshot('forward_parameter_use', installed)
        assert actual == last_installed, 'Forward parameters differ from last installed PS version'
        write(f'worker-rank{torch.distributed.get_rank()}', 'forward_matches_install',
              version=installed, step=installed + 1, parameter_count=len(actual), equal=True)

    def recover(current_models, optimizer, recv_state_dict):
        global installed, models, last_installed, bound
        result = original_recover(current_models, optimizer, recv_state_dict)
        models = current_models
        info = rank_info()
        version = [client.version if info['rank'] == 0 else None]
        # Observation-only collective propagates the actual leader's PS version.
        torch.distributed.broadcast_object_list(version, src=0)
        assert version[0] == installed + 1, (version, installed)
        installed = version[0]
        last_installed = worker_snapshot('installed', installed, optimizer, initial=not bound)
        if not bound:
            for model in models: model.register_forward_pre_hook(on_forward)
            original_step = optimizer.step
            def step(*args, **kwargs):
                result = original_step(*args, **kwargs)
                worker_snapshot('optimizer_updated', installed + 1, optimizer)
                write(f'worker-rank{torch.distributed.get_rank()}', 'optimizer_result',
                      base_version=installed, result=repr(result))
                return result
            optimizer.step = step
            bound = True
        return result

    def export(model):
        state = original_export(model)
        for layer, tensors in state.items():
            write(f'worker-rank{torch.distributed.get_rank()}', 'exported_layer',
                  version=installed + 1, layer=layer, tensors=state_record(tensors))
        return state

    def send(socket, parts, *args, **kwargs):
        if parts and bytes(parts[0]) == b'PUT':
            n = int(parts[4]); lengths = [int(v) for v in bytes(parts[5]).decode().split(',')]
            cursor, records = 6 + 3 * n, {}
            assert len(lengths) == n
            for index in range(n):
                key = bytes(parts[6 + index]).decode()
                shape = bytes(parts[6 + n + index]).decode()
                dtype = bytes(parts[6 + 2 * n + index]).decode()
                h = hashlib.sha256(); count = 0
                for frame in parts[cursor:cursor + lengths[index]]:
                    h.update(frame); count += len(frame)
                cursor += lengths[index]
                records[key] = dict(shape_wire=shape, dtype=dtype, bytes=count, sha256=h.hexdigest())
                assert dtype == 'torch.float32'
            assert cursor == len(parts)
            write(f'worker-rank{torch.distributed.get_rank()}', 'actual_put_frames',
                  version=installed + 1, group=int(parts[1]), layer=int(parts[2]), tensors=records)
        return original_send(socket, parts, *args, **kwargs)

    exchange.recover_local_state = recover
    exchange.get_send_state_dict = export
    zmq.Socket.send_multipart = send


def install_ps():
    from param_server.ps.server import BufferManager, ParameterServer
    received_round = defaultdict(int)
    original_init, original_step = ParameterServer.__init__, ParameterServer.step
    original_pseudo = ParameterServer.get_pseudo_gradient_by_group
    original_add = BufferManager.add_layer_state_dict
    owner = {}

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        owner['ps'] = self
        write('ps', 'published', version=self.version, tensors=state_record(self.storage.model_state_dict))

    def add(self, group_id, layer_id, state):
        received_round[(group_id, layer_id)] += 1
        write('ps', 'received_layer', group=group_id, layer=layer_id,
              round=received_round[(group_id, layer_id)], tensors=state_record(state))
        return original_add(self, group_id, layer_id, state)

    def step(self, gradients):
        assert self.optimizer.param_groups[0]['lr'] == 1
        assert self.optimizer.param_groups[0].get('momentum', 0) == 0
        assert self.clip_coef == 1.0
        assert set(gradients) == set(self.storage.model_state_dict)
        expected = {key: tensor_record(param.detach() - gradients[key])
                    for key, param in self.storage.model_state_dict.items()}
        write('ps', 'outer_expected', version=self.version, tensors=expected,
              rule='FP32 current - pseudo_gradient; SGD lr=1 momentum=0 no clip',
              gradient_tensors=state_record(gradients))
        result = original_step(self, gradients)
        actual = state_record(self.storage.model_state_dict)
        write('ps', 'published', version=self.version, tensors=actual,
              exact_outer_arithmetic=(actual == expected))
        assert actual == expected
        return result

    def pseudo(self, groups):
        result = original_pseudo(self, groups)
        assert list(groups) == [0], groups
        checked = {}
        for layer in self.layer_chunk:
            upload = self.storage.get_weight(0, layer)
            for key, value in upload.items():
                expected = self.storage.model_state_dict[key].detach() - value.float()
                actual = self.pseudo_gradient[0][key]
                assert torch.equal(expected, actual), key
                checked[key] = tensor_record(actual)
        assert set(checked) == set(self.storage.model_state_dict)
        write('ps', 'pseudo_gradient_verified', version=self.version, tensors=checked,
              rule='each FP32 current - actual received upload; all native keys checked')
        return result

    for cls in (BufferManager, ParameterServer):
        original_get = cls.get_layer_state_dict
        def get(self, layer_id, original=original_get):
            state = original(self, layer_id)
            write('ps', 'returned_layer', version=owner['ps'].version,
                  layer=layer_id, tensors=state_record(state))
            return state
        cls.get_layer_state_dict = get
    ParameterServer.__init__, ParameterServer.step = initialize, step
    ParameterServer.get_pseudo_gradient_by_group = pseudo
    BufferManager.add_layer_state_dict = add
