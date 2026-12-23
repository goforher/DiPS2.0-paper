"""Offline strict verification of DRAFT modern observer JSONL evidence."""
from pathlib import Path
import argparse,json
p=argparse.ArgumentParser();p.add_argument('evidence',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
rows=[]
for f in sorted(a.evidence.glob('observer-*.jsonl')):
    for line in f.read_text().splitlines():rows.append(json.loads(line))
assert rows,'No observer evidence: training has not been validated'
tensors=[r for r in rows if r['kind']=='tensor']
errors=[];checks=[]
def rank(r):return int(r['streamRank'] if r.get('streamRank') is not None else r['rank']) if r.get('streamRank') is not None or r.get('rank') is not None else None
def phase(name,version,byrank=False):
    out={}
    for r in tensors:
        if r['phase']==name and r['version']==version:
            key=(rank(r),r['name']) if byrank else r['name']
            if key in out and out[key]['sha256'] != r['summary']['sha256']:errors.append(f'inconsistent duplicate {name} v{version} {key}')
            out[key]=r['summary']
    return out
def compare(label,left,right,project=False,require_keys=True):
    mismatch=[]
    for key,val in left.items():
        other=right.get(key[-1] if project else key)
        if other is None or val['sha256']!=other['sha256'] or val['count']!=other['count']:mismatch.append(str(key))
    if require_keys and not project and set(left)!=set(right):mismatch+=list(map(str,set(right)-set(left)))
    passed=bool(left) and not mismatch
    checks.append(dict(check=label,passed=passed,tensors=len(left),mismatch=mismatch[:20]))
    if not passed:errors.append(label)
source=phase('hf_source_values',0);initial=phase('ps_initial',0)
recipes=[r for r in rows if r['kind']=='worker_recipe'];assert recipes,'no worker recipe events'
cfg=recipes[0]['config'];expected={'model.embed_tokens.weight','model.norm.weight','lm_head.weight'}
for i in range(cfg['num_hidden_layers']):
    prefix=f'model.layers.{i}.'
    for name in ['input_layernorm.weight','post_attention_layernorm.weight','self_attn.q_proj.weight','self_attn.k_proj.weight','self_attn.v_proj.weight','self_attn.o_proj.weight','self_attn.q_norm.weight','self_attn.k_norm.weight','mlp.gate.weight']:expected.add(prefix+name)
    for e in range(cfg['num_experts']):
        for proj in ['gate_proj','up_proj','down_proj']:expected.add(prefix+f'mlp.experts.{e}.{proj}.weight')
if set(source)!=expected:errors.append('HF canonical name coverage differs from full model geometry')
if sum(x['count'] for x in source.values())!=30532122624:errors.append('HF source count differs from full 30B target')
compare('checkpoint → PS v0',source,initial)
for version in range(4):
    published=initial if version==0 else phase('ps_published_values',version)
    sent=phase('ps_sent_wire',version,True);received=phase('worker_download_wire',version,True);installed=phase('installed_after_download',version,True)
    compare(f'v{version} PS published → sent',sent,published,project=True)
    compare(f'v{version} actual download frames',received,sent)
    compare(f'v{version} all installed bindings → published',installed,published,project=True)
    if {k[1] for k in installed}!=expected:errors.append(f'v{version} installed canonical union incomplete')
    if {k[0] for k in installed}!=set(range(8)):errors.append(f'v{version} installed ranks incomplete')
    if version<3:
        computed=phase('optimizer_output_pre_upload',version,True);uploaded=phase('worker_upload_wire',version,True);psrecv=phase('ps_received_wire',version,True);candidate=phase('ps_candidate',version)
        compare(f'v{version} optimizer binding → actual upload',uploaded,computed,require_keys=False)
        compare(f'v{version} upload frames → PS received frames',uploaded,psrecv)
        compare(f'v{version} PS received → actual candidate',psrecv,candidate,project=True)
        if set(candidate)!=expected:errors.append(f'v{version} aggregate candidate incomplete')
        compare(f'v{version+1} production update → numerical rule',phase('ps_published_values',version+1),phase('expected_ps_next',version+1))
for step in range(1,4):
    v=step-1;forward=phase('actual_first_forward',v,True);installed=phase('installed_after_download',v,True)
    compare(f'step{step} actual forward uses v{v}',forward,installed)
    events=[r for r in rows if r['kind']=='forward_version_check' and r['step']==step]
    if len(events)!=8 or not all(r['passed'] and r['version']==v for r in events):errors.append(f'step{step} actual forward markers missing/failed')
    if any(r.get('calculatePerTokenLoss') is not False or r.get('auxLossBackwardScale') != [0.25] for r in events):errors.append(f'step{step} actual aux scale/per-token mode differs from D2 M4 recipe')
    if any(r.get('effectiveRouterAuxCoefficient') != cfg.get('router_aux_loss_coef',0.0)/2 for r in events):errors.append(f'step{step} router auxiliary coefficient differs')
for version in range(1,4):
    updates=[r for r in rows if r['kind']=='ps_update_check' and r['version']==version]
    if len(updates)!=1 or not updates[0]['passed'] or updates[0]['changedTensors']==0:errors.append(f'v{version} nonzero production update not proven')
coverage=[r for r in rows if r['kind']=='native_storage_coverage']
if len(coverage)!=8 or not all(r['passed'] for r in coverage):errors.append('full native parameter storage coverage missing')
report={'status':'PASS' if not errors else 'FAIL','scope':'three-step FP32 sequential MoE training/production PS correctness only; observer perturbs runtime','errors':errors,'checks':checks,'canonicalTensorCount':len(source),'parameterCount':sum(x['count'] for x in source.values()),'rankCount':len(recipes),'not_proven':['cross-stack loss/gradient equality must be checked against legacy evidence','checkpoint optimizer-state save/recovery','training throughput or peak memory without observer overhead']}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));raise SystemExit(bool(errors))
