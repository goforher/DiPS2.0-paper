from pathlib import Path
import json,collections,datetime,hashlib
root=Path(__file__).resolve().parent/'r4-ps-closeout'
base=root/'training/collected/biren'
events=[json.loads(x) for x in (base/'ps-events.jsonl').read_text().splitlines()]
ps=json.loads((base/'runs/ps0/result.json').read_text())
master=json.loads((base/'state/master.json').read_text())
fmt=lambda x:datetime.datetime.fromtimestamp(x,datetime.timezone(datetime.timedelta(hours=8))).isoformat()
rounds=[]
for v in (1,2):
 pub=next(x for x in events if x['event']=='published' and x['version']==v)
 agg=next(x for x in ps['aggregations'] if x['version']==v)
 downloads={}
 for worker in ('worker1','worker2','worker3'):
  ds=[x for x in events if x['event']=='transfer_done' and x.get('action')=='download' and x.get('baseVersion')==v and x.get('workerId')==worker]
  downloads[worker]={'ranks':sorted(x['rank'] for x in ds),'lastBeijing':fmt(max(x['unixNs'] for x in ds)/1e9) if ds else None}
 rounds.append({'version':v,'publishedBeijing':fmt(pub['unixNs']/1e9),'contributions':pub['contributions'],'serviceSeconds':agg['totalSeconds'],'aggregateSeconds':agg['aggregateSeconds'],'applySeconds':agg['applySeconds'],'downloads':downloads})
summary={'job':'q32-three-20261210-r4','eventCounts':dict(collections.Counter(x['event'] for x in events)),'rounds':rounds,
'masterFinal':{k:master.get(k) for k in ('version','status','reason','targetStatus','failureEvents','unconfirmedCleanup','snapshotUnixTime')},
'psFinal':{k:ps.get(k) for k in ('version','failure','parameterElements','tensorCount')},
'finding':'Only v1 completed a global publication/download/train loop. PS v2 has no downloads and Master remains v1; not two completed loops.',
'fixedTimeoutSeconds':{'io':3600,'controlGroup':3660,'lease':3600,'join':1800,'workerRuntime':10800}}
(root/'r4-ps-summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
(root/'R4-PS-CLOSEOUT.md').write_text('''# r4 PS 最后两轮核查

r4只完成 v1 全局闭环。PS于14:26:33.433发布v1，三Worker各rank0–7回读齐全，最后回读时间分别14:30:29.512、14:30:33.691、14:30:33.788。三方随后使用v1训练到localStep32。

PS第二轮于14:41:53.811发布v2，三方仍各贡献2048token，但没有任何v2下载事件。PS result version=2且failure=null，Master最终version=1、STOPPING、reason=cluster orchestration failure、targetStatus=CANCELLED。因此不能把第二次PS局部发布写成第二次全局闭环。

两轮PS服务为714.043/569.120秒；v1另有169.347秒模型快照。正常慢轮本就达到9.5–11.9分钟；不应把10分钟训练步不增加视为死锁。Master末次心跳年龄12–26秒，未记录lease失败。外层调度器发现worker3退出137后请求集群取消；具体退出137原因由独立容器/内核诊断核查。

原始证据保持相对路径：training/collected/biren/ps-events.jsonl、runs/ps0/result.json、state/master.json及master.events.jsonl；另保留training/summary.json、spec.json和resources.jsonl。r4-ps-summary.json为可复算摘要，SHA256.json覆盖本包全部文件。运行上级 summarize-r4.py 可离线复算。

本核查未修改、启动或停止训练。所有时间为2026-12-10北京时间。
''')
hashes={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*')) if p.is_file() and p.name!='SHA256.json'}
(root/'SHA256.json').write_text(json.dumps(hashes,indent=2))
print(json.dumps({'files':len(hashes),'rounds':rounds,'master':summary['masterFinal']},indent=2))
