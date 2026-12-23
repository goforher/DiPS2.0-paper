# r4 PS 最后两轮核查

r4只完成 v1 全局闭环。PS于14:26:33.433发布v1，三Worker各rank0–7回读齐全，最后回读时间分别14:30:29.512、14:30:33.691、14:30:33.788。三方随后使用v1训练到localStep32。

PS第二轮于14:41:53.811发布v2，三方仍各贡献2048token，但没有任何v2下载事件。PS result version=2且failure=null，Master最终version=1、STOPPING、reason=cluster orchestration failure、targetStatus=CANCELLED。因此不能把第二次PS局部发布写成第二次全局闭环。

两轮PS服务为714.043/569.120秒；v1另有169.347秒模型快照。正常慢轮本就达到9.5–11.9分钟；不应把10分钟训练步不增加视为死锁。Master末次心跳年龄12–26秒，未记录lease失败。外层调度器发现worker3退出137后请求集群取消；具体退出137原因由独立容器/内核诊断核查。

原始证据保持相对路径：training/collected/biren/ps-events.jsonl、runs/ps0/result.json、state/master.json及master.events.jsonl；另保留training/summary.json、spec.json和resources.jsonl。r4-ps-summary.json为可复算摘要，SHA256.json覆盖本包全部文件。运行上级 summarize-r4.py 可离线复算。

本核查未修改、启动或停止训练。所有时间为2026-12-10北京时间。
