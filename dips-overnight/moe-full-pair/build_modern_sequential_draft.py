"""Create the SGDO common prerequisite against 215c5c6, independently of grouped work."""
from pathlib import Path
import ast,difflib,hashlib,json,tempfile,subprocess,shutil
R=Path(__file__).resolve().parent
raw=json.loads((R/'modern-patch-sources.json').read_text())['215c5c6']
f='src/di_ps/training/tp_run_worker.py';base=raw[f]['stdout']
a='''    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=manifest["learningRate"],
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.01,
        foreach=False,
    )
'''
b='''    if any(manifest.get(k) for k in ("checkpointStaging", "durableCheckpoint", "resumeGeneration")):
        raise ValueError("paired SGD smoke run does not support optimizer checkpoint recovery")
    optimizer = torch.optim.SGD(
        model.parameters(), lr=manifest["learningRate"], momentum=0.0, weight_decay=0.0, foreach=False
    )
'''
assert base.count(a)==1;after=base.replace(a,b);ast.parse(after)
diff='diff --git a/'+f+' b/'+f+'\n'+''.join(difflib.unified_diff(base.splitlines(True),after.splitlines(True),fromfile='a/'+f,tofile='b/'+f))
p=R/'modern-sequential-common-sgd0.patch';p.write_text(diff)
with tempfile.TemporaryDirectory(prefix='dips-sequential-') as tmp:
 d=Path(tmp)/f;d.parent.mkdir(parents=True);d.write_text(base)
 c=subprocess.run(['git','apply','--check',str(p)],cwd=tmp,capture_output=True,text=True);assert c.returncode==0,c.stderr
 a=subprocess.run(['git','apply',str(p)],cwd=tmp,capture_output=True,text=True);assert a.returncode==0,a.stderr
 assert d.read_text()==after
report={'status':'LOCAL_DRAFT_SYNTAX_AND_APPLICATION_PASSED_NOT_TRAINED','baseline':'215c5c6','model_core_changes':0,'PS_algorithm_changes':0,'prerequisite':{'path':str(p),'added':4,'deleted':7,'category':'common memory-feasible SGD0 optimizer prerequisite and reject unsupported checkpoint lifecycle','sha256':hashlib.sha256(p.read_bytes()).hexdigest()},'precision':'Original sequential experts and local attention are FP32, so no grouped/BF16 wrapper or F32 expert patch is installed. master parameterDtype must be FLOAT32, allowTF32 false.','topology':'TP1 PP4 DP2 EP2 CP1 ETP=TP1, 8 GPUs','entry':'Original 215c5c6 example/qwen3-30b-a3b/run.py --prepare-only, then production di_ps.distributed launch.','no_training':'Eight GPU reservation belongs to another job; do not launch until reserved/free confirmation.','evidence_boundary':'These zero model-core/PS changes describe a code path and draft, not a successful deployment. Must run unmodified baseline with only the declared common prerequisite and capture actual result.'}
(R/'modern-sequential-draft.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
