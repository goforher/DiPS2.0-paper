"""Read-only r5 PS/Master capture. No training or resource mutations."""
import importlib.util,json,sys,time,hashlib,os
from pathlib import Path
R=Path("/data/di-ps/overnight-20261202/qwen32-three-platform-20261210")
p=R/"source-r5/example/qwen32-three-platform-3h/run.py"
s=importlib.util.spec_from_file_location("capture_base",p);m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;s.loader.exec_module(m)
out=R/"diagnostics/r5-live-inputs";out.mkdir(parents=True,exist_ok=True)
deadline=1796891596.1026607
while time.time()<deadline:
 meta={"startedUnix":time.time(),"job":m.JOB,"files":{},"errors":{}}
 for name,rel in [("ps-events.jsonl","ps-events.jsonl"),("master.json","state/master.json")]:
  try:
   b=m.base.docker("biren",["exec","-w","/tmp",m.JOB+"-biren","cat","/assets/jobs/"+m.JOB+"/"+rel],timeout=35)
   if name=="master.json":json.loads(b)
   else:
    for line in b.splitlines():json.loads(line)
   tmp=out/(name+".new");tmp.write_bytes(b);tmp.replace(out/name)
   meta["files"][name]={"bytes":len(b),"sha256":hashlib.sha256(b).hexdigest(),"capturedUnix":time.time()}
  except Exception as e:meta["errors"][name]=repr(e)
 meta["finishedUnix"]=time.time();m.write(out/"capture.json",meta)
 with (out/"capture-history.jsonl").open("a") as f:f.write(json.dumps(meta)+"\n")
 print(json.dumps(meta),flush=True)
 time.sleep(min(45,max(0,deadline-time.time())))
