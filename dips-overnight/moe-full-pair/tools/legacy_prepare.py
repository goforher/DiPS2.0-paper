#!/usr/bin/env python3
"""DRAFT: prepare an isolated legacy sequential-MoE three-step experiment; never launch it.

Inputs must be the existing clean git archives. Optional fixes are OFF by default
and require a retained failure record. Observation/input fixtures are kept outside
the source trees and are not model adaptation code. This draft has not run.
"""
import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def assignment(source, name, expression):
    lines = source.splitlines(keepends=True)
    nodes = [n for n in ast.parse(source).body if isinstance(n, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
    assert len(nodes) == 1, name
    n = nodes[0]
    lines[n.lineno - 1:n.end_lineno] = [f'{name} = {expression}\n']
    return ''.join(lines)


def diff(before, after, path):
    return ''.join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                      fromfile='a/' + path, tofile='b/' + path))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legacy-source', required=True, type=Path)
    p.add_argument('--vendor-source', required=True, type=Path)
    p.add_argument('--hf', required=True, type=Path)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--shared-npz', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--fix-attention-shape', action='store_true')
    p.add_argument('--fix-fp32-unwrapping', action='store_true')
    p.add_argument('--fix-local-gqa', action='store_true')
    p.add_argument('--failure-record', type=Path)
    p.add_argument('--seq-length', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-5)
    a = p.parse_args()
    assert not a.output.exists(), a.output
    if a.fix_attention_shape or a.fix_fp32_unwrapping or a.fix_local_gqa:
        assert a.failure_record and a.failure_record.is_file(), 'Retain and cite an actual prior failure first'
    expected = {
        '3dps/param_server/common/config.py': 'a3a0de586514f97b4a8f6d9dc2399e7f85a91c74c0e6c089439593d9315ae984',
        '3dps/param_server/client/megatron_send_recv.py': '019bbe517812ac5962373c130c44d7c610ec3fa70e9ce393356d2c6c5b67c7a8',
        '3dps/param_server/integration/megatron_patch.py': 'b06f8d6479ed09acf69ee27ae816239e817fa089a01b199b26794dc1ca151340',
        '3dps/param_server/__init__.py': '608fd11ac9a6c82452330899a5793d77c4614c4ce3baa453efe80b542e6f3768',
    }
    for rel, sha in expected.items():
        assert digest(a.legacy_source / rel) == sha, (rel, 'not raw 251747b')
    attention_path = 'megatron/core/transformer/dot_product_attention.py'
    assert digest(a.vendor_source / attention_path) == '47e043f54676f34750aa4f7c760d78535f1c3c1c905a7d49ec1bfd2f9d30b80a'
    cfg = json.loads((a.hf / 'config.json').read_text())
    assert cfg['model_type'] == 'qwen3_moe' and cfg['num_hidden_layers'] == 48
    assert cfg['hidden_size'] == 2048 and cfg['num_experts'] == 128
    a.output.mkdir(parents=True)
    old, vendor = a.output / 'legacy', a.output / 'vendor'
    shutil.copytree(a.legacy_source, old)
    shutil.copytree(a.vendor_source, vendor)
    patches = a.output / 'patches'; patches.mkdir()
    config_path = old / '3dps/param_server/common/config.py'
    original = config_path.read_text()
    source = original
    changes = {
        'ps_servers': '{0: "127.0.0.1"}', 'MASTER_ADDR': '"127.0.0.1"',
        'MASTER_PORT': '56500', 'ZMQ_PORT': '56503', 'GRPC_PORT': '56504',
        'model_type': '"QWEN_3_30B_A3B"', 'PARTIAL_SYNC_RATE_THRESHOLD': '1.0',
        'ckpt': 'dict(auto_resume=False, load_ckpt_path="/inputs/init.pt", save_ckpt_path="/output/ps_ckpt")',
        'optimizer': 'dict(name="sgd", lr=1.0, momentum=0.0, weight_decay=0.0)',
        'CHECK_GROUP_NORMS': 'False',
    }
    for key, expression in changes.items(): source = assignment(source, key, expression)
    target = dict(NUM_LAYERS=cfg['num_hidden_layers'], HIDDEN_SIZE=cfg['hidden_size'],
                  MLP_RATIO=cfg['moe_intermediate_size'] / cfg['hidden_size'],
                  NUM_ATTENTION_HEAD=cfg['num_attention_heads'], NUM_KV_ATTENTION_HEAD=cfg['num_key_value_heads'],
                  VOCAB_SIZE=cfg['vocab_size'], HEAD_DIM=cfg['head_dim'], NUM_EXPERTS=cfg['num_experts'])
    anchor = 'if model_type not in MODEL_TYPE_LIST:'
    assert source.count(anchor) == 1
    source = source.replace(anchor, 'MODEL_TYPE_LIST.append("QWEN_3_30B_A3B")\n'
        + 'MODEL_PARAM_DICT["QWEN_3_30B_A3B"] = ' + repr(target) + '\n\n' + anchor)
    source = source.replace('torch.bfloat16', 'torch.float32')
    configured = source
    if a.fix_attention_shape:
        before = '"self_attention.linear_proj.weight": {"shape": (hidden_size, hidden_size)'
        assert source.count(before) == 1
        source = source.replace(before, '"self_attention.linear_proj.weight": {"shape": (hidden_size, attn_head_dim*num_attention_heads)')
    config_path.write_text(source)
    (patches / 'deployment-config.patch').write_text(diff(original, configured, '3dps/param_server/common/config.py'))
    (patches / 'model-attention-shape.patch').write_text(diff(configured, source, '3dps/param_server/common/config.py'))
    rel = '3dps/param_server/integration/megatron_patch.py'
    before = (old / rel).read_text(); after = before
    if a.fix_fp32_unwrapping:
        needle = 'model_list = [model[i].module.module for i in range(len(model))]'
        assert after.count(needle) == 2
        after = 'from megatron.training.utils import unwrap_model\n' + after.replace(needle, 'model_list = unwrap_model(model)')
    (old / rel).write_text(after)
    (patches / 'common-fp32-unwrapping.patch').write_text(diff(before, after, rel))
    before = (vendor / attention_path).read_text(); after = before
    if a.fix_local_gqa:
        needle = '        if self.config.use_rotary_emb_implement == \'flash_attn\':\n            sk, b, ng, hn = key.shape'
        assert after.count(needle) == 1
        replacement = ('        if self.config.use_rotary_emb_implement == \'apex\' and not self.use_flash_attn:\n'
            '            repeat = self.num_attention_heads_per_partition // self.num_query_groups_per_partition\n'
            '            key = key.repeat_interleave(repeat, dim=2)\n'
            '            value = value.repeat_interleave(repeat, dim=2)\n' + needle)
        after = after.replace(needle, replacement)
    (vendor / attention_path).write_text(after)
    (patches / 'common-local-gqa.patch').write_text(diff(before, after, attention_path))
    tools_dir = a.output / 'tools'; tools_dir.mkdir()
    for name in ('legacy_worker_entry.py', 'legacy_observe.py', 'legacy_service_entry.py', 'legacy_run.py', 'legacy_check.py'):
        shutil.copy2(Path(__file__).parent / name, tools_dir / name)
    recipe = dict(steps=3, steps_per_sync=1, tp=1, pp=4, dp=2, ep=2, etp=1,
        seq_length=a.seq_length, microbatch=1, accumulation=4, global_batch=8,
        lr=a.lr, dtype='float32', optimizer='sgd', momentum=0, weight_decay=0,
        gradient_clip=0, tf32=False, router_aux_loss_coef=cfg.get('router_aux_loss_coef', .001),
        outer_optimizer='sgd', outer_lr=1, outer_momentum=0, outer_clip=None,
        row_formula='step*8 + dp_rank*4 + microbatch_index',
        loss_requirement='all microbatches have equal positive supervised-token count')
    manifest = dict(status='DRAFT_PREPARED_NOT_EXECUTED', legacy_revision='251747b9bd3b2ac34c9cb8626dafac5815265cf4',
        vendor_revision='46db178e57ce5d48581c70ec197b1686ec234516',
        legacy_source=str(a.legacy_source.resolve()), vendor_source=str(a.vendor_source.resolve()),
        hf=str(a.hf.resolve()), checkpoint=str(a.checkpoint.resolve()), shared_npz=str(a.shared_npz.resolve()),
        checkpoint_exists=a.checkpoint.is_file(), input_npz_sha256=digest(a.shared_npz),
        hf_config=cfg, recipe=recipe, addresses=['127.0.0.1'],
        original_critical_sha256=expected,
        fixes=dict(attention_shape=a.fix_attention_shape, fp32_unwrapping=a.fix_fp32_unwrapping, local_gqa=a.fix_local_gqa),
        failure_record_sha256=digest(a.failure_record) if a.failure_record else None,
        files_sha256={str(f.relative_to(a.output)): digest(f) for f in a.output.rglob('*') if f.is_file()},
        unresolved=['Actual image imports/CLI compatibility and native FP32 kernels unexecuted',
                    'Shared NPZ labels/masks and tokenizer semantics require validation',
                    'Whole-model memory and all three production PS rounds untested',
                    'Observation hooks/dry-run launcher are drafts, not passed acceptance'])
    (a.output / 'PREPARED.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'status': manifest['status'], 'output': str(a.output)}))


if __name__ == '__main__': main()
