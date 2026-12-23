#!/usr/bin/env python3
"""CPU component regression. This is NOT complete Qwen/Di-PS service training."""
import ast
import hashlib
import importlib.util
import json
import os
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / os.environ.get('RESULT_SUBDIR', 'results-v2')
C = dict(model_type="qwen3_moe", num_hidden_layers=48, hidden_size=32,
         num_experts=128, moe_intermediate_size=16, num_attention_heads=8,
         num_key_value_heads=2, head_dim=8)
PP, EP = int(os.environ.get('MOE_TEST_PP', '2')), 2


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem.replace('-', '_'), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_functions(source, namespace, names=None):
    tree = ast.parse(source)
    definitions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                   and (names is None or n.name in names)]
    exec(compile(ast.Module(body=definitions, type_ignores=[]), '<production-functions>', 'exec'), namespace)
    return namespace


def fixture_tensor(name, shape):
    seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator).mul_(0.0625)


class NativeFixture:
    """Synthetic state_dict contract; no claim to instantiate Megatron GPTModel."""
    def __init__(self, pp_rank, ep_rank, modern=False):
        self.first_layer = pp_rank * (C['num_hidden_layers'] // PP)
        self.config = SimpleNamespace(num_moe_experts=C['num_experts'])
        self.values = {}
        self.expert_names = []
        self.initial = {}
        h, f, n = C['hidden_size'], C['moe_intermediate_size'], C['num_experts'] // EP
        for local_layer in range(C['num_hidden_layers'] // PP):
            layer = self.first_layer + local_layer
            prefix = f'decoder.layers.{local_layer}.'
            w1, w2 = torch.empty(n, h, 2*f), torch.empty(n, f, h)
            for e in range(n):
                expert = ep_rank*n+e
                for key, shape in [('gate', (f, h)), ('up', (f, h)), ('down', (h, f))]:
                    name = f'model.layers.{layer}.mlp.experts.{expert}.{key}_proj.weight'
                    value = fixture_tensor(name, shape).bfloat16().float()
                    self.initial[name] = value
                    if key == 'gate': w1[e, :, :f] = value.t()
                    elif key == 'up': w1[e, :, f:] = value.t()
                    else: w2[e] = value.t()
            suffix = 'mlp.experts.impl.' if modern else 'mlp.experts.'
            for key, value in [('weight1', w1.reshape(h, -1)), ('weight2', w2.reshape(-1, h))]:
                name = prefix + suffix + key
                self.values[name] = torch.nn.Parameter(value)
                self.expert_names.append(name)
            # Non-expert controls allow the unmodified production bindings to run.
            other = {'input_layernorm.weight': (h,), 'pre_mlp_layernorm.weight': (h,),
                     'self_attention.linear_proj.weight': (h, 64),
                     'self_attention.q_layernorm.weight': (8,),
                     'self_attention.k_layernorm.weight': (8,),
                     'self_attention.linear_qkv.weight': (96, h),
                     'mlp.router.weight': (C['num_experts'], h)}
            for key, shape in other.items():
                self.values[prefix+key] = torch.nn.Parameter(fixture_tensor(prefix+key, shape))

    def state_dict(self):
        return {k: v.detach() for k, v in self.values.items()}

    def named_parameters(self):
        return iter(self.values.items())

    def local_step(self):
        # Every expert is exercised; routing, attention and complete Qwen loss are outside scope.
        h, f, n = C['hidden_size'], C['moe_intermediate_size'], C['num_experts'] // EP
        loss = torch.zeros(())
        for k1, k2 in zip(self.expert_names[::2], self.expert_names[1::2]):
            w1, w2 = self.values[k1].view(n, h, 2*f), self.values[k2].view(n, f, h)
            x = fixture_tensor('shared_ffn_input', (n, 2, h))*16
            gate, up = x.bmm(w1[:, :, :f]), x.bmm(w1[:, :, f:])
            y = (torch.nn.functional.silu(gate)*up).bmm(w2)
            loss = loss + y.square().sum()
        loss.backward()
        changed_elements=0
        experts_updated=0
        with torch.no_grad():
            for name in self.expert_names:
                p = self.values[name]
                assert p.grad is not None and torch.isfinite(p.grad).all()
                assert (p.grad.reshape(n,-1).count_nonzero(dim=1)>0).all()
                before=p.clone()
                p.add_(p.grad, alpha=-0.05)
                changed=(p!=before).reshape(n,-1).count_nonzero(dim=1)
                assert (changed>0).all(), 'an expert projection had no representable local update'
                changed_elements+=int(changed.sum())
                experts_updated+=int((changed>0).sum())
                p.grad = None
        return dict(loss=float(loss.detach()),changed_elements=changed_elements,
                    changed_native_expert_projections=experts_updated)


def reference_decode(model, ep_rank):
    result = {}
    h, f, n = C['hidden_size'], C['moe_intermediate_size'], C['num_experts'] // EP
    for i, (k1, k2) in enumerate(zip(model.expert_names[::2], model.expert_names[1::2])):
        a, b = model.values[k1].detach().reshape(n,h,2*f), model.values[k2].detach().reshape(n,f,h)
        for e in range(n):
            prefix = f'model.layers.{model.first_layer+i}.mlp.experts.{ep_rank*n+e}.'
            result[prefix+'gate_proj.weight'] = a[e,:,:f].t().clone()
            result[prefix+'up_proj.weight'] = a[e,:,f:].t().clone()
            result[prefix+'down_proj.weight'] = b[e].t().clone()
    return result


def equal(a, b):
    assert set(a) == set(b), ('key_set', len(a), len(b))
    for k in a:
        assert a[k].shape == b[k].shape and torch.equal(a[k], b[k]), ('value', k)


def digest(values):
    h = hashlib.sha256()
    for k, v in sorted(values.items()):
        h.update(k.encode()); h.update(v.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def grouped_to_canonical(grouped):
    out = {}
    h, f, n = C['hidden_size'], C['moe_intermediate_size'], C['num_experts']
    for layer, values in grouped.items():
        a = values[f'decoder.layers.{layer}.mlp.experts.weight1'].view(n,h,2*f)
        b = values[f'decoder.layers.{layer}.mlp.experts.weight2'].view(n,f,h)
        for e in range(n):
            prefix = f'model.layers.{layer}.mlp.experts.{e}.'
            out[prefix+'gate_proj.weight'] = a[e,:,:f].t().clone()
            out[prefix+'up_proj.weight'] = a[e,:,f:].t().clone()
            out[prefix+'down_proj.weight'] = b[e].t().clone()
    return out


def canonical_to_grouped(values):
    out = {}
    h, f, n = C['hidden_size'], C['moe_intermediate_size'], C['num_experts']
    for layer in range(C['num_hidden_layers']):
        a, b = torch.empty(n,h,2*f), torch.empty(n,f,h)
        for e in range(n):
            prefix = f'model.layers.{layer}.mlp.experts.{e}.'
            a[e,:,:f] = values[prefix+'gate_proj.weight'].t()
            a[e,:,f:] = values[prefix+'up_proj.weight'].t()
            b[e] = values[prefix+'down_proj.weight'].t()
        out[f'decoder.layers.{layer}.mlp.experts.weight1'] = a.reshape(h,-1)
        out[f'decoder.layers.{layer}.mlp.experts.weight2'] = b.reshape(-1,h)
    return out


def merge_on_root(local, rank):
    gathered = [None]*4 if rank == 0 else None
    dist.gather_object(local, gathered, dst=0)
    if rank:
        return None
    out = {}
    for part in gathered:
        assert not (set(out) & set(part)), 'duplicate ownership'
        out.update(part)
    return out


def main():
    started = time.monotonic()
    torch.set_num_threads(1)
    rank = int(os.environ['RANK'])
    dist.init_process_group('gloo')
    pp_rank, ep_rank = rank // (4//PP), rank % EP
    edp_rank = (rank % (4//PP))//EP
    ep_groups = [dist.new_group([0,1]), dist.new_group([2,3])]
    dp_groups = [dist.new_group(list(range(s*(4//PP),(s+1)*(4//PP)))) for s in range(PP)]
    edp_groups = [dist.new_group(list(range(s*(4//PP)+e,(s+1)*(4//PP),EP)))
                  for s in range(PP) for e in range(EP)]
    ps = SimpleNamespace(
        get_expert_tensor_parallel_world_size=lambda:1,
        get_expert_model_parallel_world_size=lambda:EP,
        get_expert_model_parallel_rank=lambda:ep_rank,
        get_expert_model_parallel_group=lambda:ep_groups[rank//EP],
        get_expert_data_parallel_rank=lambda:edp_rank,
        get_expert_data_parallel_group=lambda:edp_groups[pp_rank*EP+ep_rank],
        get_data_parallel_group=lambda **kw:dp_groups[pp_rank],
    )
    env = dict(torch=torch, dist=dist, parallel_state=ps, MOE_LAYER_KEY='mlp.experts',
               config=SimpleNamespace(NUM_EXPERTS=128,HIDDEN_SIZE=32),
               get_args=lambda:SimpleNamespace(moe_grouped_gemm=True),
               is_rank_for_log=lambda:False)
    parent = load_functions((ROOT/'variants/legacy-parent-send.py').read_text(), env.copy())
    legacy = load_functions((ROOT/'variants/legacy-grouped-only-send.py').read_text(), env.copy())
    modern_parent = load_module(ROOT/'variants/modern-parent.py')
    modern = load_module(ROOT/'variants/modern-grouped-only.py')
    old_model, new_model = NativeFixture(pp_rank,ep_rank), NativeFixture(pp_rank,ep_rank,True)
    equal(old_model.initial, new_model.initial)
    negatives = {}
    # Expert schema is a separate legacy prerequisite; dense geometry is not tested here.
    geometry = dict(hidden_size=32,num_attention_heads=8,num_kv_attention_heads=2,
                    mlp_ratio=3,vocab_size=256,num_experts=128,head_dim=8,moe_intermediate_size=16)
    schemas = {}
    for label, filename in [('parent','legacy-parent-config.py'),('patched','legacy-grouped-only-config.py')]:
        fn=load_functions((ROOT/'variants'/filename).read_text(),{'torch':torch},['get_param_shapes'])['get_param_shapes']
        schemas[label]=fn(geometry)
    assert 'mlp.experts.weight1' not in schemas['parent']
    assert schemas['patched']['mlp.experts.weight1']['shape']==(32,4096)
    assert schemas['patched']['mlp.experts.weight2']['shape']==(2048,32)
    negatives['legacy_parent_expert_schema_missing']=True
    # One tensor lets all ranks finish the gather even if its root rejects the name.
    baseline = SimpleNamespace(config=old_model.config, first_layer=old_model.first_layer,
        state_dict=lambda:{old_model.expert_names[0]:old_model.values[old_model.expert_names[0]].detach()})
    try: parent['get_send_state_dict_ep'](baseline); old_error = None
    except Exception as e:
        assert isinstance(e,IndexError) and traceback.extract_tb(e.__traceback__)[-1].name=='get_send_state_dict_ep'
        old_error = type(e).__name__+': '+str(e)
    errors = [None]*4; dist.all_gather_object(errors, old_error)
    assert all(bool(e)==(i%(4//PP)==0) for i,e in enumerate(errors))
    negatives['legacy_parent_and_patch_withdrawal'] = errors
    try: modern_parent.native_bindings(new_model,C,1,PP,pp_rank,EP,ep_rank)
    except KeyError as e:
        assert 'mlp.experts.local_experts.0.linear_fc1.weight' in str(e)
        negatives['modern_parent_and_patch_withdrawal'] = str(e)
    else: raise AssertionError('unmodified modern parent unexpectedly accepted grouped state')
    views = modern.native_bindings(new_model,C,1,PP,pp_rank,EP,ep_rank,moe_expert_backend='grouped-gemm')
    views = {k:v for k,v in views.items() if '.mlp.experts.' in k}
    equal(views, new_model.initial)
    # Parent replica routing is independently tested using real Gloo broadcasts.
    exchange = json.loads((ROOT/'modern-exchange.json').read_text())
    for rev, expected_correct in [('215c5c6',False),('af940b0',True)]:
        fn = load_functions(exchange[rev]['stdout'],{'parallel_state':ps},['replica_group'])['replica_group']
        group = fn(new_model.expert_names[0]); marker = torch.tensor([rank],dtype=torch.int64)
        dist.broadcast(marker, src=dist.get_process_group_ranks(group)[0], group=group)
        expected_marker=pp_rank*(4//PP)+ep_rank
        if ep_rank == 1: assert (int(marker)==expected_marker) == expected_correct
        if expected_correct: assert int(marker)==expected_marker
        negatives['replica_group_'+rev] = {'marker':int(marker),'rank':rank,'group_size':dist.get_world_size(group)}
    # Offset/swap errors must be visible to a complete-key/value oracle.
    corrupt = dict(views); first = next(k for k in views if 'gate_proj' in k)
    up = first.replace('gate_proj','up_proj'); corrupt[first],corrupt[up]=corrupt[up],corrupt[first]
    try: equal(corrupt,new_model.initial)
    except AssertionError: negatives['gate_up_swap_detected']=True
    else: raise AssertionError('swap negative control escaped')
    for name, pp_arg, ep_arg in [('wrong_ep',pp_rank,1-ep_rank),('wrong_pp',1-pp_rank,ep_rank)]:
        wrong=modern.native_bindings(new_model,C,1,PP,pp_arg,EP,ep_arg,moe_expert_backend='grouped-gemm')
        wrong={k:v for k,v in wrong.items() if '.mlp.experts.' in k}
        try: equal(wrong,new_model.initial)
        except AssertionError: negatives[name+'_detected']=True
        else: raise AssertionError(name+' escaped')
    initial=merge_on_root(old_model.initial if edp_rank==0 else {},rank)
    if rank==0:
        keys=sorted(initial); lengths=[initial[k].numel() for k in keys]
        p_old=torch.cat([initial[k].flatten() for k in keys]); p_new=p_old.clone(); p_ref=p_old.clone()
        buf_old,buf_new,buf_ref=[None],[None],None
        kernel=load_functions((ROOT/'legacy-custom-sgd.py').read_text(),
            dict(torch=torch,List=List,Optional=Optional,Tensor=torch.Tensor),['_single_tensor_sgd'])['_single_tensor_sgd']
    expected_local=old_model.initial
    rounds=[]
    for step in range(1,4):
        equal(reference_decode(old_model,ep_rank),expected_local);equal(views,expected_local)
        installed_digest=digest(expected_local)
        old_stats,new_stats=old_model.local_step(),new_model.local_step()
        assert old_stats==new_stats and old_stats['loss']>0
        equal(reference_decode(old_model,ep_rank),views)
        sent=legacy['get_send_state_dict_ep'](old_model)
        old_full=merge_on_root(grouped_to_canonical(sent),rank)
        new_full=merge_on_root({k:v.clone() for k,v in views.items()} if edp_rank==0 else {},rank)
        oracle_full=merge_on_root(reference_decode(old_model,ep_rank) if edp_rank==0 else {},rank)
        packet=[None]
        if rank==0:
            equal(old_full,oracle_full);equal(new_full,oracle_full)
            candidate_old=torch.cat([old_full[k].flatten() for k in keys])
            candidate_new=torch.cat([new_full[k].flatten() for k in keys])
            for p,candidate,buf in [(p_old,candidate_old,buf_old),(p_new,candidate_new,buf_new)]:
                kernel([p],[p-candidate],buf,None,None,weight_decay=0.,momentum=.9,lr=.8,
                       dampening=0.,nesterov=True,maximize=False,has_sparse_grad=False,
                       delay_factor=1.,buffer_size=1,total_grad=[None],momentum_update=True)
            grad=p_ref-candidate_old
            if buf_ref is None: buf_ref=grad.clone()
            else: buf_ref.mul_(.9).add_(grad)
            p_ref.add_(grad.add(buf_ref,alpha=.9),alpha=-.8)
            assert torch.equal(p_old,p_new) and torch.equal(p_old,p_ref)
            previous_projection=p_ref_before_projection if step>1 else torch.cat([initial[k].flatten() for k in keys])
            projection=p_old.to(torch.bfloat16).float()
            changed_projection=int((projection!=previous_projection).count_nonzero())
            assert changed_projection>0, 'PS version changed without a changed BF16 model'
            p_ref_before_projection=projection.clone()
            chunks=projection.split(lengths)
            returned={k:v.reshape(initial[k].shape).clone() for k,v in zip(keys,chunks)}
            packet[0]=returned
            rounds.append(dict(step=step,base_version=step-1,published_version=step,
                expert_keys=len(old_full),elements=candidate_old.numel(),
                bf16_changed_elements_from_previous=changed_projection,
                candidate_sha256=digest(old_full),ps_fp32_sha256=hashlib.sha256(p_old.numpy().tobytes()).hexdigest(),
                readback_bf16_projection_sha256=digest(returned),candidate_equal=True,ps_equal=True,ps_oracle_equal=True))
        dist.broadcast_object_list(packet,src=0);returned=packet[0]
        legacy['recover_local_state_ep']([old_model],canonical_to_grouped(returned))
        with torch.no_grad():
            for k,v in views.items():v.copy_(returned[k])
        expected_local={k:returned[k] for k in views}
        equal(reference_decode(old_model,ep_rank),expected_local);equal(views,expected_local)
        result=dict(step=step,base_version=step-1,installed_input_sha256=installed_digest,
                    old_ffn=old_stats,new_ffn=new_stats,readback_equal=True)
        with (RESULTS/f'rank-{rank}.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
    negs=[None]*4 if rank==0 else None;dist.gather_object(negatives,negs,dst=0)
    if rank==0:
        report=dict(status='PASS',scope='synthetic CPU parameter-exchange component regression; no complete Qwen training or PS RPC',
                    torch_version=torch.__version__,config=C,world_size=4,pp=PP,ep=EP,edp=4//PP//EP,tp=1,etp=1,
                    rounds=rounds,negative_controls=negs,elapsed_wall_seconds=time.monotonic()-started,
                    production_functions_executed=['legacy get_send_state_dict_ep / recover_local_state_ep and grouped helpers',
                        'new native_bindings','old and new replica_group','legacy _single_tensor_sgd'])
        (RESULTS/'RESULT.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(dict(status='PASS',rounds=3,expert_keys=rounds[0]['expert_keys'],elements=rounds[0]['elements'])),flush=True)
    dist.destroy_process_group()


if __name__=='__main__':main()
