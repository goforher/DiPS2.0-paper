"""Collect numerical receipts and timings only. No credentials or job capabilities."""
import importlib.util
import json
from pathlib import Path
import sys

m=importlib.util.spec_from_file_location("study_site",Path(__file__).with_name("site.py"))
site=importlib.util.module_from_spec(m)
m.loader.exec_module(site)


def get(node, name):
    return json.loads(site.do(node,["cat",name]))


def collect(tag):
    out=Path(site.ROOT["M"])/"evidence"/tag
    result=json.loads((out/"measurement.json").read_text())
    cuts={}
    owner="H"
    for n in (0,1):
        if result["arm"]=="AB" and n==1: owner="M"
        name=f"ps{n}"
        source=f"{site.ROOT[owner]}/{tag}/runs/{name}/result.json"
        row=get(owner,source)
        assert row["failure"] is None and row["version"]==len(result["commits"])
        cuts[name]={k:row.get(k) for k in ("version","psId","partitionDigest","failure","cpuAffinity","tensorCount","parameterElements","maxHostRssBytes")}
        cuts[name]["aggregations"]=[{k:v for k,v in a.items() if k in ("version","totalSeconds","computeSeconds","globalCommitWaitSeconds","contributionTokens")} for a in row["aggregations"]]
        cuts[name]["transfers"]=[{k:t[k] for k in ("action","rank","workerId","bytes","seconds","version")} for t in row["transfers"]]
    guards={}
    for name in ("worker1","worker2"):
        if result["mode"]!="native": continue
        cfg=get("H",f"{site.ROOT['H']}/{tag}/{name}.json")
        guards[name]={k:cfg[k] for k in ("backend","platform","gpuDevices","tensorParallelSize","pipelineParallelSize")}
        for rank in range(4):
            r=get("H",f"{site.ROOT['H']}/{tag}/runs/{name}/training/rank-{rank}.json")
            assert r["localStep"]==18 and r["completedVersion"]==18
            guards[name][f"rank{rank}"]=[{k:t.get(k) for k in ("action","version","bytes","seconds","completedUnixTime")} for t in r["transfers"]]
    (out/"phase-timings.json").write_text(json.dumps({"ps":cuts,"workers":guards},separators=(",",":")))
    print(tag,"receipts collected")


if __name__=="__main__":
    for tag in sys.argv[1:]: collect(tag)
