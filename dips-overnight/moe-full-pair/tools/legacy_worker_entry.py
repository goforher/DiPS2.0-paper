#!/usr/bin/env python3
"""DRAFT: raw vendor pretrain, shared input fixture, and external observations.

No implicit FP32 unwrap/GQA fix. Any production prerequisite must be an explicit
counted patch prepared after an actual failure. This entry has not been run.
"""
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np
import torch

sys.path[:0] = ['/vendor', '/legacy/3dps', '/probe']
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
import param_server  # Raw 251747b applies its production patch once on import.
from legacy_observe import install_worker, rank_info, write
import legacy_observe as observe
install_worker()

spec = importlib.util.spec_from_file_location('frozen_vendor_pretrain', '/vendor/pretrain_gpt.py')
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)
assert 'param_server.apply_patches' not in open('/vendor/pretrain_gpt.py').read(), 'Do not use live dirty vendor entry'

npz = np.load('/inputs/shared.npz', allow_pickle=False)
assert set(npz.files) <= {'tokens', 'masks', 'lengths'} and {'tokens', 'masks'} <= set(npz.files)
tokens, masks = npz['tokens'], npz['masks']
assert tokens.ndim == masks.ndim == 2 and tokens.shape[1] == masks.shape[1] + 1
assert len(tokens) >= 24 and len(tokens) == len(masks)
assert np.isin(masks[:24], [0, 1]).all()
counts = masks[:24].sum(axis=1)
assert (counts > 0).all() and (counts == counts[0]).all(), 'Unequal masks make the two baseline loss normalizations differ'
hf_config = json.load(open('/tokenizer/config.json'))
assert tokens[:24].min() >= 0 and tokens[:24].max() < hf_config['vocab_size']
batch_cursor = {}


class FixtureDataset(torch.utils.data.Dataset):
    def __len__(self): return len(tokens)
    def __getitem__(self, index): return {'text': torch.from_numpy(tokens[index].astype(np.int64))}


def dataset_provider(num_samples):
    return FixtureDataset(), None, None


def shared_batch(unused_iterator):
    from megatron.core import parallel_state as parallel
    from megatron.training import get_args
    if not (parallel.is_pipeline_first_stage() or parallel.is_pipeline_last_stage()):
        return None, None, None, None, None
    info = rank_info()
    version = observe.installed
    micro = batch_cursor.get(version, 0)
    assert 0 <= version < 3 and micro < 4, (version, micro)
    batch_cursor[version] = micro + 1
    row = version * 8 + info['dp'] * 4 + micro
    assert get_args().seq_length == masks.shape[1], 'Shared input must already have the frozen sequence length'
    ids = torch.as_tensor(tokens[row:row + 1], dtype=torch.long, device='cuda')
    loss_mask = torch.as_tensor(masks[row:row + 1], dtype=torch.float32, device='cuda')
    seq = masks.shape[1]
    attention = torch.triu(torch.ones((1, 1, seq, seq), dtype=torch.bool, device='cuda'), diagonal=1)
    positions = torch.arange(seq, dtype=torch.long, device='cuda').view(1, seq)
    write(f'worker-rank{info["rank"]}', 'actual_batch', **info, version=version,
          microbatch=micro, row_id=row, tokens=tokens[row, :-1].tolist(),
          labels=tokens[row, 1:].tolist(), loss_mask=masks[row].tolist(),
          supervised_tokens=int(counts[row]))
    return ids[:, :-1].contiguous(), ids[:, 1:].contiguous(), loss_mask, attention, positions


original_loss = entry.loss_func
original_model_provider = entry.model_provider
def model_provider(*args, **kwargs):
    from megatron.training import get_args
    assert get_args().padded_vocab_size == hf_config['vocab_size'], 'Tokenizer padding must match the checkpoint geometry'
    return original_model_provider(*args, **kwargs)


def loss_func(mask, output):
    result = original_loss(mask, output)
    info = rank_info()
    write(f'worker-rank{info["rank"]}', 'actual_loss', **info, version=observe.installed,
          local_ce_sum=float(result[0].detach()), local_tokens=int(result[1]),
          finite=bool(torch.isfinite(result[0])))
    return result


entry.get_batch = shared_batch
entry.loss_func = loss_func
dataset_provider.is_distributed = True
entry.pretrain(dataset_provider, model_provider, entry.ModelType.encoder_or_decoder,
               entry.forward_step, args_defaults={'tokenizer_type': 'HuggingFaceTokenizer'})
