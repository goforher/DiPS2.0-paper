#!/usr/bin/env python3
"""DRAFT full-manifest acceptance check; absent observations are failures."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    assert not a.output.exists()
    rows = []
    for path in sorted((a.run / 'observations').glob('*.jsonl')):
        for line in path.read_text().splitlines():
            row = json.loads(line); row['source_file'] = path.name; rows.append(row)
    assert rows, 'No observation files'
    maps = defaultdict(dict)
    checks = []
    duplicate_count, conflicts = 0, []
    def check(name, condition, **details):
        checks.append(dict(name=name, passed=bool(condition), **details))
    for row in rows:
        if 'tensors' not in row: continue
        role = 'ps' if row['source_file'] == 'ps.jsonl' else 'worker'
        version = row.get('version', row.get('round'))
        key = (role, row['event'], version)
        for name, record in row['tensors'].items():
            value = record['sha256']
            if name in maps[key]:
                duplicate_count += 1
                if maps[key][name] != value: conflicts.append(dict(stage=list(key), parameter=name))
            maps[key][name] = value
    check('replica/double-observation consistency', not conflicts,
          checked=duplicate_count, conflicts=conflicts)
    published = {v: maps[('ps', 'published', v)] for v in range(4)}
    for version, values in published.items():
        check('complete PS publication', len(values) == 12627, version=version, count=len(values))
    for version in range(4):
        check('all installed shards equal actual PS publication',
              maps[('worker', 'installed', version)] == published[version] and len(published[version]) == 12627,
              version=version)
        check('PS readback equals publication', maps[('ps', 'returned_layer', version)] == published[version]
              and len(published[version]) == 12627, version=version)
    for version in (1, 2, 3):
        base = maps[('worker', 'optimizer_updated', version)]
        check('complete optimizer state coverage', len(base) == 12627, version=version)
        changed = sum(value != published[version - 1].get(key) for key, value in base.items())
        check('local optimizer actually changes parameters', changed > 0 and len(base) == 12627,
              version=version, changed_native_parameters=changed)
        for role, stage in [('worker', 'exported_layer'), ('worker', 'actual_put_frames'), ('ps', 'received_layer')]:
            check('optimizer → export → actual frames → received equality',
                  maps[(role, stage, version)] == base and len(base) == 12627,
                  version=version, stage=stage)
        check('complete pseudo-gradient arithmetic validation',
              len(maps[('ps', 'pseudo_gradient_verified', version)]) == 12627, version=version)
        check('actual outer arithmetic matches prediction',
              any(r['event'] == 'published' and r.get('version') == version and
                  r.get('exact_outer_arithmetic') is True for r in rows), version=version)
    for version in (0, 1, 2):
        check('forward uses actual installed version',
              maps[('worker', 'forward_parameter_use', version)] == published[version]
              and len(published[version]) == 12627, training_step=version + 1, version=version)
    initial = [r for r in rows if r['event'] == 'initial_binding_check']
    check('initial full binding and optimizer ownership on eight ranks',
          len(initial) == 8 and {r['rank'] for r in initial} == set(range(8)) and
          all(not r['missing'] and not r['extra'] and not r['value_mismatches'] and r['optimizer_bound'] for r in initial))
    losses = [r for r in rows if r['event'] == 'actual_loss']
    check('three steps of finite loss on 24 microbatches', len(losses) == 24 and all(r['finite'] for r in losses))
    batches = [r for r in rows if r['event'] == 'actual_batch']
    for pp in (0, 3):
        selected = [r for r in batches if r['pp'] == pp]
        check('shared input row coverage', len(selected) == 24 and
              sorted(r['row_id'] for r in selected) == list(range(24)), pp=pp)
    ce = {}
    for version in (0, 1, 2):
        subset = [r for r in losses if r['version'] == version]
        ce[str(version + 1)] = (sum(r['local_ce_sum'] for r in subset) /
            sum(r['local_tokens'] for r in subset)) if subset else None
    summary = dict(status='PASS' if all(c['passed'] for c in checks) else 'FAIL',
        checks=checks, training_ce_by_step=ce, first_step_uses_v0=True, third_step_uses_v2=True,
        boundary='Full checkpoint correctness check only, with costly tensor-hash instrumentation. No throughput or adaptation-cost conclusion.',
        failed_checks=[c for c in checks if not c['passed']])
    # Do not turn desired protocol facts into unconditional results.
    summary['first_step_uses_v0'] = any(c['name'] == 'forward uses actual installed version' and c.get('training_step') == 1 and c['passed'] for c in checks)
    summary['third_step_uses_v2'] = any(c['name'] == 'forward uses actual installed version' and c.get('training_step') == 3 and c['passed'] for c in checks)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('checks', 'failed_checks')}))
    assert summary['status'] == 'PASS', a.output


if __name__ == '__main__': main()
