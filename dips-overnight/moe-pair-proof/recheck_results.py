#!/usr/bin/env python3
"""Offline evidence checks (standard library + Git), no training or GPU."""
import hashlib
import json
import subprocess
from pathlib import Path

R=Path(__file__).resolve().parent


def read(name):
    return json.loads((R/name).read_text())


def changed_lines(name):
    p=subprocess.run(['git','apply','--numstat',str(R/name)],check=True,capture_output=True,text=True)
    return sum(int(x) for line in p.stdout.splitlines() for x in line.split('\t')[:2])


def main():
    table=[]
    all_rounds=[]
    for tag,pp,edp in [('v2-pp2-r1',2,1),('v2-edp2-r1',1,2)]:
        result=read('results-'+tag+'/RESULT.json')
        status=read(tag+'-status.json')
        assert status['returncode']==0 and not status['gpu_devices_exposed']
        assert result['status']=='PASS' and result['pp']==pp and result['edp']==edp
        assert result['ep']==2 and result['world_size']==4
        assert len(result['rounds'])==3
        for name,expected in status['input_sha256'].items():
            assert hashlib.sha256((R/name).read_bytes()).hexdigest()==expected,(tag,name)
        ranks=[[json.loads(line) for line in (R/('results-'+tag)/f'rank-{i}.jsonl').read_text().splitlines()]
               for i in range(4)]
        for step,row in enumerate(result['rounds'],1):
            assert row['base_version']==step-1 and row['published_version']==step
            assert row['expert_keys']==18432 and row['elements']==9437184
            assert row['candidate_equal'] and row['ps_equal'] and row['ps_oracle_equal']
            assert row['bf16_changed_elements_from_previous']>0
            for records in ranks:
                assert len(records)==3
                v=records[step-1]
                assert v['base_version']==step-1 and v['readback_equal']
                assert v['old_ffn']==v['new_ffn']
                assert v['old_ffn']['changed_elements']>0
                assert v['old_ffn']['changed_native_expert_projections']==(48//pp)*64*2
            # Count each expert only once when EDP replicas exist.
            unique=ranks if edp==1 else ranks[:2]
            table.append(dict(topology=f'PP{pp}/EP2/EDP{edp}',round=step,
                              local_changed_elements=sum(v[step-1]['old_ffn']['changed_elements'] for v in unique),
                              bf16_projection_changed_elements=row['bf16_changed_elements_from_previous'],
                              exact_parameter_checks=True,base_version=step-1))
        for rank,v in enumerate(result['negative_controls']):
            for field in ['legacy_parent_expert_schema_missing','gate_up_swap_detected','wrong_ep_detected','wrong_pp_detected']:
                assert v[field]
            assert 'local_experts.0.linear_fc1.weight' in v['modern_parent_and_patch_withdrawal']
            expected=(rank//(4//pp))*(4//pp)+rank%2
            assert v['replica_group_af940b0']['marker']==expected
            if rank%2: assert v['replica_group_215c5c6']['marker']!=expected
        all_rounds.append(result['rounds'])
    # Topology did not change the once-counted candidate or PS state.
    assert all_rounds[0]==all_rounds[1]
    counts=dict(legacy_exchange=changed_lines('variants/legacy-grouped-only-send.patch'),
                legacy_expert_schema=changed_lines('variants/legacy-grouped-only-config.patch'),
                modern_layout=changed_lines('variants/modern-grouped-only.patch'),
                modern_replica_predicate=changed_lines('variants/modern-replica-only.patch'))
    assert counts==dict(legacy_exchange=122,legacy_expert_schema=5,modern_layout=13,modern_replica_predicate=2)
    print(json.dumps(dict(status='PASS',scope='offline component evidence checks, not complete model acceptance',
                          rows=table,isolated_patch_counts=counts,
                          total_model_adaptation_reduction_proven=False),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
