"""Build local review drafts only; does not run training or modify remote code."""
from pathlib import Path
import ast,difflib,hashlib,json
ROOT=Path(__file__).resolve().parent
raw=json.loads((ROOT/'modern-patch-sources.json').read_text())
base={k:v['stdout'] for k,v in raw['215c5c6'].items() if v['rc']==0}
after=dict(base)
def repl(path,old,new):
    assert after[path].count(old)==1,(path,old,after[path].count(old))
    after[path]=after[path].replace(old,new)
p='src/di_ps/models/megatron_qwen.py'
repl(p,'    attention_backend: str = "local",\n','    attention_backend: str = "local",\n    moe_expert_backend: str = "sequential",\n')
repl(p,'    moe = config.get("model_type") == "qwen3_moe"\n','''    moe = config.get("model_type") == "qwen3_moe"
    if moe_expert_backend not in ("sequential", "grouped-gemm"):
        raise ValueError("unsupported MoE expert backend")
    grouped = moe_expert_backend == "grouped-gemm"
    if grouped and not moe:
        raise ValueError("grouped-gemm requires a MoE model")
    if grouped:
        from megatron.core.transformer.moe import grouped_gemm_util as gg

        if not gg.grouped_gemm_is_available():
            raise RuntimeError("grouped-gemm requires the vendor grouped_gemm extension")
''')
repl(p,'            moe_grouped_gemm=False,','            moe_grouped_gemm=grouped,')
repl(p,'        num_experts=config["num_experts"] if moe else None,\n    )\n','''        num_experts=config["num_experts"] if moe else None,
        moe_grouped_gemm=grouped,
        moe_use_legacy_grouped_gemm=grouped,
    )
    if grouped:
        from di_ps.models.megatron_grouped_experts import BF16GroupedExperts

        spec.submodules.mlp.submodules.experts.module = BF16GroupedExperts
''')
after['src/di_ps/models/megatron_grouped_experts.py']=raw['af940b0']['src/di_ps/models/megatron_grouped_experts.py']['stdout']
p='src/di_ps/models/qwen_layout.py'
repl(p,'    ep_rank: int = 0,\n','    ep_rank: int = 0,\n    moe_expert_backend: str = "sequential",\n')
repl(p,'''                gate, up = values[local + "linear_fc1.weight"].chunk(2, dim=0)
                bindings[canonical + "gate_proj.weight"] = gate
                bindings[canonical + "up_proj.weight"] = up
                direct[canonical + "down_proj.weight"] = local + "linear_fc2.weight"
''','''                if moe_expert_backend == "grouped-gemm":
                    count = config["num_experts"] // ep
                    hidden = config["hidden_size"]
                    w1 = values[native + "mlp.experts.impl.weight1"].view(count, hidden, -1)
                    w2 = values[native + "mlp.experts.impl.weight2"].view(count, -1, hidden)
                    gate, up = w1[local_expert].transpose(0, 1).chunk(2, dim=0)
                    bindings[canonical + "down_proj.weight"] = w2[local_expert].transpose(0, 1)
                else:
                    gate, up = values[local + "linear_fc1.weight"].chunk(2, dim=0)
                    direct[canonical + "down_proj.weight"] = local + "linear_fc2.weight"
                bindings[canonical + "gate_proj.weight"] = gate
                bindings[canonical + "up_proj.weight"] = up
''')
p='src/di_ps/models/runtime.py'
repl(p,'        ep_rank: int = 0,\n','        ep_rank: int = 0,\n        moe_expert_backend: str = "sequential",\n')
repl(p,'        attention_backend: str = "local",\n','        attention_backend: str = "local",\n        moe_expert_backend: str = "sequential",\n')
p='src/di_ps/training/tp_run_worker.py'
repl(p,'    if ".experts.local_experts." in name:','    if ".experts." in name:')
repl(p,'        attention_backend=attention["attentionBackend"],\n','        attention_backend=attention["attentionBackend"],\n        moe_expert_backend=manifest.get("moeExpertBackend", "sequential"),\n')
repl(p,'        ep_rank=expert_coordinates(rank, manifest)[0],\n','        ep_rank=expert_coordinates(rank, manifest)[0],\n        moe_expert_backend=manifest.get("moeExpertBackend", "sequential"),\n')
p='src/di_ps/distributed/worker.py'
repl(p,'            attentionBackend=training.get("attentionBackend", "local"),\n','            attentionBackend=training.get("attentionBackend", "local"),\n            moeExpertBackend=training.get("moeExpertBackend", "sequential"),\n')
p='src/di_ps/distributed/cli.py'
repl(p,'            attentionBackend=getattr(args, "attention_backend", "local"),\n','            attentionBackend=getattr(args, "attention_backend", "local"),\n            moeExpertBackend=getattr(args, "moe_expert_backend", "sequential"),\n')
repl(p,'    create.add_argument("--cp", type=int, default=1)\n','''    create.add_argument("--cp", type=int, default=1)
    create.add_argument(
        "--moe-expert-backend", choices=("sequential", "grouped-gemm"), default="sequential"
    )
''')
p='example/qwen3-30b-a3b/run.py'
repl(p,'    p.add_argument("--cp", type=int, default=1)\n','''    p.add_argument("--cp", type=int, default=1)
    p.add_argument(
        "--moe-expert-backend", choices=["sequential", "grouped-gemm"], default="sequential"
    )
''')
repl(p,'            str(cp),\n','            str(cp),\n            "--moe-expert-backend",\n            args.moe_expert_backend,\n')
patchdir=ROOT/'modern-draft-patches';patchdir.mkdir(exist_ok=True)
def make_patch(name,before,after):
    out=[];stats=[]
    for p in sorted(set(before)|set(after)):
        a,b=before.get(p,''),after.get(p,'')
        if a==b:continue
        ast.parse(b,filename=p)
        lines=list(difflib.unified_diff(a.splitlines(True),b.splitlines(True),fromfile='a/'+p if p in before else '/dev/null',tofile='b/'+p))
        out.append('diff --git a/'+p+' b/'+p+'\n'+('new file mode 100644\n' if p not in before else '')+''.join(lines))
        stats.append({'path':p,'added':sum(l.startswith('+') and not l.startswith('+++') for l in lines),'deleted':sum(l.startswith('-') and not l.startswith('---') for l in lines)})
    text=''.join(out);(patchdir/name).write_text(text)
    return {'path':str(patchdir/name),'sha256':hashlib.sha256(text.encode()).hexdigest(),'files':stats,'added':sum(x['added'] for x in stats),'deleted':sum(x['deleted'] for x in stats)}
patches=[make_patch('01-grouped-fixed-etp.patch',base,after)]
grouped=dict(after)
p='src/di_ps/training/tp_run_worker.py'
repl(p,'''    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=manifest["learningRate"],
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01,
        foreach=False,
    )
''','''    if any(manifest.get(k) for k in ("checkpointStaging", "durableCheckpoint", "resumeGeneration")):
        raise ValueError("paired SGD smoke run does not support optimizer checkpoint recovery")
    optimizer = torch.optim.SGD(
        model.parameters(), lr=manifest["learningRate"], momentum=0.0, weight_decay=0.0, foreach=False
    )
''')
patches.append(make_patch('02-common-sgd0-no-checkpoint.patch',grouped,after))
sgd=dict(after)
p='src/di_ps/models/megatron_grouped_experts.py'
repl(p,'''        parameters = {
            name: value.to(torch.bfloat16) for name, value in self.impl.named_parameters()
        }
        output, bias = torch.func.functional_call(
            self.impl, parameters, (hidden.to(torch.bfloat16), tokens_per_expert), strict=True
        )
        return output.to(hidden.dtype), bias
''','''        # Paired prerequisite: vendor grouped kernel must pass FP32 forward/backward qualification.
        return self.impl(hidden, tokens_per_expert)
''')
patches.append(make_patch('03-common-fp32-expert-compute-UNQUALIFIED.patch',sgd,after))
for label,tree in [('baseline',base),('draft-paired',after)]:
    for p,t in tree.items():
        f=ROOT/('modern-'+label)/p;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(t)
(ROOT/'modern-draft-patches.json').write_text(json.dumps({'status':'LOCAL_DRAFT_NOT_GPU_TESTED','base':'215c5c6','reference':'af940b0','scope':'TP1 ETP1 PP4 DP2 EP2 CP1 allgather; three-step PS acceptance; no checkpoint recovery; no independent ETP or alltoall feature claim','patches':patches,'excluded':['independent ETP','alltoall selector','checkpoint schema upgrade/recovery','ETP coordinate/PS changes','all future scenarios outside fixed topology'],'cautions':['Original baselines must be attempted first. These are candidate changes, not proven necessary adaptation costs.','FP32 grouped kernel is unqualified on C500. If it fails, precision recipe and patch must be revised on both sides.','Recipe config must set parameterDtype FLOAT32 on master and matched loss mask/data/optimizer/clip/outer update.','No remote file was modified.']},indent=2)+'\n')
print(json.dumps(patches,indent=2))
