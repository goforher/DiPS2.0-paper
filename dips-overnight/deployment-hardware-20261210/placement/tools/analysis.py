"""Freeze CPU predictions and compare with native outcomes using Master commit time."""
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

DURATION = 10_000_000_000


def read(path):
    return json.loads(path.read_text())


def fingerprint(document):
    return hashlib.sha256(json.dumps(document,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def count(row):
    if row["status"] != "SUCCEEDED" or not row["confirmedCleanup"]:
        raise ValueError("unsuccessful attempt")
    commits=row["commits"]
    if len(commits)!=18 or [c["version"] for c in commits] != list(range(1,len(commits)+1)):
        raise ValueError("partial or duplicated event stream")
    previous=row["runningNs"]
    for commit in commits:
        n=commit["version"]-1
        if not (previous<commit["placementMonotonicNs"]) or set(commit["psIds"]) != {"ps0","ps1"} or row["partitionDigest"]!=commit["partitionDigest"]:
            raise ValueError("inconsistent publication")
        for worker in ("worker1","worker2"):
            if commit["contributionTokens"][worker]!=row[worker]["stepTokens"][n]:
                raise ValueError("published token count differs from native step receipt")
        previous=commit["placementMonotonicNs"]
    ret={"tag":row["tag"],"arm":row["arm"],"runId":row["runId"],
         "predictionDigestAtAdmission":row.get("predictionDigestAtAdmission"),
         "perVersionWorkerTokensDigest":fingerprint([c["contributionTokens"] for c in commits]),
         "partitionDigest":row["partitionDigest"],"completedVersions":len(commits)}
    for label,start in [("fromRunning",row["runningNs"]),("fromVersion1",commits[0]["placementMonotonicNs"])]:
        if previous<start+DURATION: raise ValueError("trial ends before cutoff")
        pub=[c for c in commits if start<c["placementMonotonicNs"]<=start+DURATION]
        tokens=sum(sum(c["contributionTokens"].values()) for c in pub)
        ret[label]={"seconds":10,"tokens":tokens,"tokensPerSecond":tokens/10,"versions":[c["version"] for c in pub]}
    return ret


def summaries(rows):
    out={}
    for k in ("fromRunning","fromVersion1"):
        rates={arm:[r[k]["tokensPerSecond"] for r in rows if r["arm"]==arm] for arm in ("AA","AB")}
        med={arm:median(vals) for arm,vals in rates.items()}
        out[k]={"samples":rates,"median":med,"range":{a:[min(v),max(v)] for a,v in rates.items()},
                "splitChangePercent":100*(med["AB"]/med["AA"]-1) if med["AA"] else None}
    return out


def main(root,command):
    frozen=root/"frozen-prediction.json"
    if command=="freeze":
        tags=["probe-aa-fixed","probe-ab-fixed"]
        if frozen.exists(): raise ValueError("prediction already frozen")
    else:
        tags=["npu-aa1","npu-ab1","npu-ab2","npu-aa2","npu-aa3","npu-ab3"]
    rows=[count(read(root/"evidence"/t/"measurement.json")) for t in tags]
    if len({r["perVersionWorkerTokensDigest"] for r in rows})!=1 or len({r["partitionDigest"] for r in rows})!=1:
        raise ValueError("placements differ in workload or shard membership")
    obj={"rows":rows,"throughput":summaries(rows)}
    if command=="freeze":
        with frozen.open("x") as f: print(json.dumps(obj,indent=2),file=f)
    else:
        pred=read(frozen)
        if pred["rows"][0]["partitionDigest"]!=rows[0]["partitionDigest"]:raise ValueError("partition changed")
        if any(fingerprint(pred)!=r["predictionDigestAtAdmission"] for r in rows):raise ValueError("trial did not observe frozen predictions")
        obj["cpuAndNativeTokenSequencesMatch"]=pred["rows"][0]["perVersionWorkerTokensDigest"]==rows[0]["perVersionWorkerTokensDigest"]
        obj["predicted"]=pred["throughput"]
        (root/"native-results.json").write_text(json.dumps(obj,indent=2))
    print(json.dumps(obj["throughput"]))

if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),sys.argv[2])
