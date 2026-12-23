#!/usr/bin/env python3
"""DRAFT local-only launcher; default prints a plan and starts nothing.

Execution requires a fresh explicit allocation receipt AND current empty GPUs.
--stop addresses only this task's two labelled containers. Never starts downloads
or touches an existing source tree. The draft has not passed an end-to-end run.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time


def call(argv, **kwargs):
    return subprocess.run(argv, check=True, text=True, capture_output=True, **kwargs).stdout


def stop_owned(names, task):
    for name in names:
        p = subprocess.run(['docker', 'inspect', name], text=True, capture_output=True)
        if p.returncode: continue
        obj = json.loads(p.stdout)[0]
        assert obj['Config']['Labels'].get('dips.moe.task') == task, ('Not owned', name)
        subprocess.run(['docker', 'stop', '-t', '10', name], check=True)


def worker_args(cfg, recipe, python='python3'):
    args = [python, '-m', 'torch.distributed.run', '--nnodes', '1', '--nproc-per-node', '8', '--node-rank', '0',
            '--master-addr', '127.0.0.1', '--master-port', '16901', '/probe/legacy_worker_entry.py']
    values = {
        '--num-layers': cfg['num_hidden_layers'], '--hidden-size': cfg['hidden_size'],
        '--ffn-hidden-size': cfg['moe_intermediate_size'], '--moe-ffn-hidden-size': cfg['moe_intermediate_size'],
        '--num-attention-heads': cfg['num_attention_heads'], '--num-query-groups': cfg['num_key_value_heads'],
        '--kv-channels': cfg['head_dim'], '--num-experts': cfg['num_experts'],
        '--moe-router-topk': cfg['num_experts_per_tok'], '--moe-router-score-function': 'softmax',
        '--moe-router-load-balancing-type': 'aux_loss', '--moe-token-dispatcher-type': 'allgather',
        '--moe-aux-loss-coeff': recipe['router_aux_loss_coef'], '--moe-router-dtype': 'fp32',
        '--transformer-impl': 'local', '--attention-backend': 'unfused',
        '--normalization': 'RMSNorm', '--norm-epsilon': cfg['rms_norm_eps'],
        '--position-embedding-type': 'rope', '--use-rotary-emb-implement': 'apex',
        '--rotary-base': cfg['rope_theta'], '--max-position-embeddings': cfg['max_position_embeddings'],
        # Existing clean vendor padding API: TP1 and tokenizer length <= target
        # yield exactly the checkpoint's vocabulary; no new padded-vocab CLI.
        '--make-vocab-size-divisible-by': cfg['vocab_size'],
        '--tokenizer-type': 'HuggingFaceTokenizer', '--tokenizer-model': '/tokenizer',
        '--tensor-model-parallel-size': '1', '--pipeline-model-parallel-size': '4',
        '--expert-model-parallel-size': '2', '--expert-tensor-parallel-size': '1',
        '--micro-batch-size': '1', '--global-batch-size': '8', '--seq-length': recipe['seq_length'],
        '--optimizer': 'sgd', '--sgd-momentum': '0', '--weight-decay': '0', '--clip-grad': '0',
        '--lr': recipe['lr'], '--min-lr': recipe['lr'], '--lr-decay-style': 'constant',
        '--lr-warmup-fraction': '0', '--hidden-dropout': '0', '--attention-dropout': '0',
        '--train-iters': '3', '--eval-iters': '0', '--eval-interval': '100000',
        '--seed': '42', '--log-interval': '1', '--distributed-timeout-minutes': '60',
        '--group_id': '0', '--group_weight': '1', '--sync_step': '1',
    }
    for name, value in values.items(): args.extend([name, str(value)])
    args.extend(['--use-mcore-models', '--qk-layernorm', '--group-query-attention', '--swiglu',
        '--untie-embeddings-and-output-weights', '--disable-bias-linear', '--attention-softmax-in-fp32',
        '--no-gradient-accumulation-fusion', '--no-masked-softmax-fusion', '--no-persist-layer-norm',
        '--no-load-optim', '--no-load-rng', '--no-save-optim', '--use_ps'])
    return args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', required=True, type=Path)
    p.add_argument('--task-id', required=True)
    p.add_argument('--worker-image', required=True)
    p.add_argument('--worker-python', default='/opt/di-ps-venv/bin/python')
    p.add_argument('--ps-image', default='sha256:47ba4f7a97dd4720e34953719004a960843c2862cd9ae56b6a834479070426b5')
    p.add_argument('--lease', type=Path)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--stop', action='store_true')
    p.add_argument('--timeout-seconds', type=int, default=21600)
    a = p.parse_args()
    assert re.fullmatch('[a-z][a-z0-9-]{0,23}', a.task_id)
    assert re.fullmatch('sha256:[0-9a-f]{64}', a.worker_image)
    assert re.fullmatch('sha256:[0-9a-f]{64}', a.ps_image)
    root = a.prepared.resolve(); m = json.loads((root / 'PREPARED.json').read_text())
    ps, worker = 'dips-moe-legacy-ps-' + a.task_id, 'dips-moe-legacy-worker-' + a.task_id
    if a.stop:
        assert not a.execute
        stop_owned([worker, ps], a.task_id); return
    out = root / 'runs' / a.task_id
    tools = root / 'tools'
    common = ['--pull=never', '--init', '--label', 'dips.moe.task=' + a.task_id,
              '-v', str(out) + ':/output', '-v', str(tools) + ':/probe:ro',
              '-v', str(root / 'legacy') + ':/legacy:ro', '-v', m['checkpoint'] + ':/inputs/init.pt:ro',
              '-e', 'PS_SERVERS=127.0.0.1', '-e', 'HF_HUB_OFFLINE=1', '-e', 'TRANSFORMERS_OFFLINE=1']
    service_script = '''set -eu
python3 -u /probe/legacy_service_entry.py master >/output/master.log 2>&1 &
master=$!
for i in $(seq 1 120); do grep -q 'master is running' /output/master.log && break; kill -0 "$master"; sleep 1; done
grep -q 'master is running' /output/master.log
python3 -u /probe/legacy_service_entry.py ps >/output/ps.log 2>&1 &
ps=$!
wait -n "$master" "$ps"
'''
    ps_cmd = ['docker', 'run', '-d', '--name', ps, '--network', 'none', '--cpus', '12',
        '--memory', '512g', '--shm-size', '8g', '-w', '/output', *common,
        '-e', 'PYTHONPATH=/legacy/3dps:/probe', '-e', 'PS_FRAMEWORK=cpu_ps',
        '-e', 'OMP_NUM_THREADS=8', '-e', 'MKL_NUM_THREADS=8',
        '--entrypoint', '/bin/bash', a.ps_image, '-c', service_script]
    env = dict(PYTHONPATH='/vendor:/legacy/3dps:/probe', PS_FRAMEWORK='megatron',
        OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',
        NCCL_IB_DISABLE='1', MCCL_IB_DISABLE='1', NCCL_NET='Socket',
        NCCL_SOCKET_IFNAME='lo', MCCL_SOCKET_IFNAME='lo', GLOO_SOCKET_IFNAME='lo',
        CUDA_DEVICE_MAX_CONNECTIONS='1', MACA_SMALL_PAGESIZE_ENABLE='1',
        LD_LIBRARY_PATH='/opt/mxdriver/lib:/opt/maca/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib',
        PYTORCH_ENABLE_SAME_RAND_A100='1', PYTORCH_ENABLE_SAME_RANK_A100='1',
        MACA_KERNEL_TIMEOUT='500000', SET_DEVICE_NUMA_PREFERRED='1')
    env_args = [item for k, v in env.items() for item in ['-e', k + '=' + v]]
    work_cmd = ['docker', 'run', '-d', '--name', worker, '--network', 'container:' + ps,
        '--memory', '384g', '--shm-size', '80g', '--ulimit', 'memlock=-1:-1',
        '--device', '/dev/dri', '--device', '/dev/mxcd', '-w', '/vendor', *common,
        '-v', '/opt/mxdriver:/opt/mxdriver:ro',
        '-v', str(root / 'vendor') + ':/vendor:ro', '-v', m['hf'] + ':/tokenizer:ro',
        '-v', m['shared_npz'] + ':/inputs/shared.npz:ro', *env_args,
        '--entrypoint', '/bin/bash', a.worker_image, '-c',
        'export PATH=/opt/conda/bin:/usr/sbin:/sbin:$PATH; exec "$@" >/output/worker.log 2>&1',
        'dips-legacy-worker', *worker_args(m['hf_config'], m['recipe'], a.worker_python)]
    plan = dict(status='DRAFT_NOT_EXECUTED', task_id=a.task_id, prepared=str(root),
        output=str(out), devices=list(range(8)), destination_addresses=['127.0.0.1'],
        network='PS network none; worker shares that namespace', ps_argv=ps_cmd, worker_argv=work_cmd,
        lease_schema={'task_id': a.task_id, 'devices': list(range(8)), 'allocated_to_task': True,
                      'checked_at_utc': 'YYYY-MM-DDTHH:MM:SS+00:00'},
        safety='Lease is a record of an actual allocation check, not something this script can grant.')
    if not a.execute:
        print(json.dumps(plan, indent=2)); return
    assert a.lease and a.lease.is_file(), 'Need a fresh actual allocation receipt'
    lease = json.loads(a.lease.read_text())
    assert lease['task_id'] == a.task_id and lease['devices'] == list(range(8)) and lease['allocated_to_task'] is True
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(lease['checked_at_utc'])).total_seconds()
    assert 0 <= age < 300, 'Allocation check is stale'
    assert not out.exists(), 'Preserve existing evidence and use a new task ID'
    for name in (ps, worker):
        assert subprocess.run(['docker', 'inspect', name], capture_output=True).returncode != 0
    for value in (m['checkpoint'], m['shared_npz'], m['hf']): assert Path(value).exists(), value
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))) * 1024
    assert available >= 700 * 2**30, 'Full FP32 PS/worker observations need conservative CPU RAM headroom'
    assert shutil.disk_usage(root).free >= 2.5 * Path(m['checkpoint']).stat().st_size, 'Need room for two production PS snapshots'
    smi = call(['mx-smi']); assert 'no process found' in smi.lower(), 'A device has a running process'
    out.mkdir(parents=True)
    (out / 'PLAN.json').write_text(json.dumps(plan, indent=2) + '\n')
    shutil.copy2(a.lease, out / 'ALLOCATION.json')
    (out / 'before-smi.txt').write_text(smi)
    started = []
    try:
        call(ps_cmd); started.append(ps)
        deadline = time.monotonic() + min(3600, a.timeout_seconds)
        while time.monotonic() < deadline:
            if (out / 'master.log').exists() and 'all ps servers are ready' in (out / 'master.log').read_text(errors='replace'): break
            assert json.loads(call(['docker', 'inspect', ps]))[0]['State']['Running'], 'PS failed before GPU start'
            time.sleep(2)
        else: raise TimeoutError('PS readiness timeout; no GPU worker launched')
        # Recheck immediately before device exposure; the actual allocation receipt remains required.
        assert 'no process found' in call(['mx-smi']).lower()
        call(work_cmd); started.append(worker)
        result = call(['docker', 'wait', worker], timeout=a.timeout_seconds).strip()
        (out / 'worker-exit-code').write_text(result + '\n')
        assert result == '0', 'Retain this first failure before preparing another variant'
        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline:
            if (out / 'ps.log').read_text(errors='replace').count('Finish save checkpoint for snapshot') >= 3: break
            time.sleep(2)
        (out / 'STATUS.json').write_text(json.dumps(dict(status='WORKER_EXITED_NEEDS_FULL_EVIDENCE_CHECK',
            worker_exit=0, note='Three steps/version markers alone are not numerical acceptance')) + '\n')
    finally:
        stop_owned(list(reversed(started)), a.task_id)


if __name__ == '__main__': main()
