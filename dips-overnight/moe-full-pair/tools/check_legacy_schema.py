"""CPU real-checkpoint load through frozen legacy production functions."""
from pathlib import Path
import runpy,json,traceback,hashlib,difflib,gc,time
import torch
r=Path('/task');out=r/'schema-check-20261211';out.mkdir(exist_ok=False)
torch.set_num_threads(8)
cfgpath=r/'sources/legacy-251747b/3dps/param_server/common/config.py'
initpath=r/'sources/legacy-251747b/3dps/param_server/common/initialize.py'
src=cfgpath.read_text();cfg=runpy.run_path(str(cfgpath));init=runpy.run_path(str(initpath))
hf=json.loads((r/'model/config.json').read_text())
geometry=dict(dtype=torch.float32,num_layers=48,hidden_size=2048,vocab_size=151936,num_attention_heads=32,num_kv_attention_heads=4,mlp_ratio=768/2048,head_dim=128,num_experts=128)
checkpoint=r/'outputs/qwen3-moe-flat-fp32.pt'
report={'scope':'real full checkpoint with original load_model/check_state_dict; CPU only, no service/network/training','baseline':'251747b','geometry':{k:str(v) if k=='dtype' else v for k,v in geometry.items()},'attempts':[]}
for fixed in (False,True):
 code=src
 if fixed:
  old='"self_attention.linear_proj.weight": {"shape": (hidden_size, hidden_size)'
  new='"self_attention.linear_proj.weight": {"shape": (hidden_size, attn_head_dim*num_attention_heads)'
  assert code.count(old)==1
  code=code.replace(old,new)
  (out/'attention-shape.patch').write_text(''.join(difflib.unified_diff(src.splitlines(True),code.splitlines(True),fromfile='a/3dps/param_server/common/config.py',tofile='b/3dps/param_server/common/config.py')))
  ns={};exec(compile(code,str(cfgpath),'exec'),ns);cfg=ns
 shapes=cfg['get_param_shapes'](geometry)
 for value in shapes.values():value['dtype']=torch.float32
 t=time.monotonic();rec={'shape_fix':fixed,'schema_fp32_configuration':True}
 try:
  state=init['load_model'](str(checkpoint),48,list(range(48)),shapes)
  rec.update(status='PASS',native_tensors=len(state),numel=sum(t.numel() for t in state.values()),dtypes=sorted(set(str(t.dtype) for t in state.values())))
  assert rec['native_tensors']==12627 and rec['numel']==30532122624
  del state
 except Exception as e:
  rec.update(status='FAIL',error=repr(e),traceback=traceback.format_exc())
 rec['wall_seconds']=time.monotonic()-t;report['attempts'].append(rec)
 (out/'RESULT.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(rec),flush=True);gc.collect()
assert report['attempts'][0]['status']=='FAIL'
assert 'linear_proj.weight' in report['attempts'][0]['error']
assert report['attempts'][1]['status']=='PASS'
