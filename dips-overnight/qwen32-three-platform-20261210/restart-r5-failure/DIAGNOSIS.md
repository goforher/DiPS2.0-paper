# r5 外部停止与昆仑资源冲突

2026-12-10 北京时间。只读诊断；未停止、重启或修改其他任务。

**r5 再次被一条外部 Docker stop 命令中断。随后独立 vLLM 部署占用昆仑 0–3 卡，原训练的 8 卡条件已不满足。此时继续按原 TP8 配方重启会与现存任务冲突。**

| 时间/对象 | 直接观测 | 原始证据 |
|---|---|---|
| 15:14:20 | sudo PID 789113 查询 r5 容器 ID；PID 789170 执行 `docker --host unix:///var/run/docker.sock stop --time 25 q32-three-20261210-r5-kunlun` | `stop-audit.txt`、`stop-session.txt` |
| 15:14:47.989491 | `q32-three-20261210-r5-kunlun` 退出，ExitCode=137、OOMKilled=false | `r5-container-state.txt`，原始 UTC 为 07:14:47.98949131Z |
| 15:15:12 | 已停止后，原调度器才尝试容器内清理与收集 | `stop-audit.txt`；不能把该后续清理命令当成先行停止原因 |
| 15:15:58 | 4 个 vLLM TP Worker（PID 795249–795252）启动 | `vllm-owner.txt` |
| 15:17:47 起的只读检查 | 0–3 卡各约 39,752 MiB，主要进程 `VLLM::Worker_TP0` 到 `TP3`；4–7 卡空闲 | `xpu-smi.txt` 为保存时的再次采样；即时首次观测时间为 15:17:47 |

## 当前占卡任务的准确标识

- 主机：`ailab@10.201.6.48`，经沐曦跳板。
- 容器：`GuoWang-Qwen-Deploy-Matrix-20261210`。
- 容器 ID：`9c7d636e403530935f25b6793bbf088e4eff32192d6bdd0b06d67021eb8a671c`。
- 镜像：`vllm-kunlun:0.25.1-dev-2d0d2620`。
- 项目标签：`org.heterogeneous-pd.project=guowang-qwen-matrix`。
- 卡进程：PID 795249、795250、795251、795252；父 PID 794065，进程名 `VLLM::EngineCor`。
- 归属验证：四个 PID 的 `/proc/<pid>/cgroup` 均包含上述完整容器 ID，`docker inspect` 确认名称，`docker top` 再次列出相同四个 PID。

这只确定停止路径与当前资源归属，不推断操作者身份、停止授权或业务意图。未把该事件记为训练代码故障或硬件故障。r4 的已有首轮全局同步证据不因此失效，r5 的稳定同步验收没有完成。

## 证据与复核

`collect.py` 保存了只读采集命令，`COLLECTION.json` 记录命令、返回码、字节数、SHA-256；`SHA256SUMS` 覆盖此目录交付文件。资源占用是瞬时状态，协调释放后须重新确认空闲，再恢复原 8 卡训练。不要对这些独立 vLLM 进程使用训练任务的清理命令。

`kernel-order.txt` 查询 15:12–15:18 的 Xid、kernel task timeout 与 OOM 关键词，本次没有匹配，文件为空，末端 `grep` 返回 1（并非 SSH 连接失败）。这不证明内核从未有过问题，只说明该窗口未观察到这些模式；已记录的先行 Docker stop 是直接终止路径证据。
