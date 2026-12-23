import json,time,collections
from pathlib import Path
r=Path("/data/di-ps/overnight-20261202/qwen32-three-platform-20261210")
o=r/"artifacts/verification/q32-three-20261210-r5"
result={"unixTime":time.time(),"remainingMinutes":round((1796891596.1026607-time.time())/60,2)}
p=o/"resources.jsonl"
if p.exists() and p.stat().st_size:
 x=json.loads(p.read_text().splitlines()[-1]);result["resourceAge"]=round(time.time()-x["unixTime"],1);result["workers"]={}
 for n,v in x.get("progress",{}).items():
  z={k:v[k] for k in ("localStep","version","phase","status","notReady") if k in v};z["latest"]={k:(v.get("latest") or {}).get(k) for k in ("step","baseVersion","loss","seconds","gradNorm")};result["workers"][n]=z
p=r/"diagnostics/r5-live-inputs/master.json"
if p.exists():
 x=json.loads(p.read_text());result["master"]={k:x.get(k) for k in ("status","version","reason","failureEvents","workerHealth")}
p=r/"diagnostics/r5-live-inputs/ps-events.jsonl"
if p.exists():
 e=[json.loads(v) for v in p.read_text().splitlines()];result["psEventCounts"]=dict(collections.Counter(x["event"] for x in e));result["lastPSEvent"]=e[-1] if e else None
 result["published"]=[x for x in e if x["event"]=="published"]
for name in ("FIRST-SYNC-GATE-PASS.json","STABLE-SYNC-GATE-PASS.json","training/summary.json"):
 p=o/name
 if p.exists():result[name]=json.loads(p.read_text())
print(json.dumps(result,ensure_ascii=False,indent=2))