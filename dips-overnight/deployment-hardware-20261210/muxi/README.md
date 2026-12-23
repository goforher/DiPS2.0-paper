# 沐曦 C500 原生慢 Worker 实验

Qwen2.5-7B-Instruct 在沐曦运行真实 Megatron 前向、反向和 Adam 更新。Worker 1 使用卡 0–3，双组作业的 Worker 2 使用卡 4–7。每组 TP1/PP4/DP1。每步梯度累积 2 个序长 64 的样本，监督 token 为 128。输入训练集的 128 行 token 完全相同，128 行 mask 也完全相同，因 Worker 数改变引起的行索引差异不会改变所见数值。两组作业和单快组共用原始权重与数据。

单四卡同步先导使用原有三步 BF16 通信及 Nesterov PS 配方。其版本确认间隔为 92.04 和 95.72 秒。这组数据用于先导估时。正式异步路径使用原机已有的 bd4c787 训练源、原生全分片发布及 PostgreSQL，通信为 FLOAT32，计算为 BF16，PS 策略为 bounded-stale-async-v1，maxStaleness=0、serverLearningRate=0.5、H=1。原布局使用的 megatron-distributed 模式缺少 PS 协调的持久化支持，正式作业统一使用 replicated Adam，并关闭梯度规约与参数提取的 optimizer overlap。主机上原版源码保留，测量使用独立副本，补丁给每个 rank 的本地训练步骤记录 UTC 墙钟时间，并仅对慢化组的 Worker 2 加入显式等待。

训练环境沿用 SHA-256 为 `912c1213ff84d82807907cf82690e6eef9ffdee1e2303c15bfeb3b6081d3f53d` 的已安装镜像。独立作业根目录为 `/data/di-ps/deployment-hardware-20261210-mx1`。固定窗口从所有角色完成训练起点的持久化 cut、且任何 Worker 更新发布之前开始。为避免把首步编译时间用作热周期，校准输入使用仅快 Worker 的第 2、3、4 步完成时刻之间的两个间隔。正式窗口事前规定为 240 秒和六个中位周期向上取整二者较大值。慢组每步延迟固定为两个中位周期向上取整。快组保留原始 240 秒观测和相同起点的正式截止快照；两组双 Worker 对照直接按冻结时长采集。

`tools/prepare.py` 创建独立凭据、PostgreSQL schema 和角色配置。`tools/run.sh` 对应专用目录的 `tools/run-with-window.sh`，启动原生角色及观察器。校准脚本从真实 rank-0 步骤记录冻结周期和延迟。成对运行脚本仅在快 Worker 基线成功退出、正式窗口落盘时启动原速组和慢化组。原始证据按作业分目录保存。单四卡先导结果见 [summary.json](solo-sync/summary.json)。

## 固定窗口与贡献计数

快组校准的两个周期为 167.91 和 94.08 秒，中位数为 130.99 秒。正式窗口长 786 秒，慢化组 Worker 2 的四个流水线 rank 每个本地训练步开始时均等待 262 秒。三个配置都请求每个 Worker 执行八步。下表按实际数据库快照间隔计时。每个 Worker 完成的监督 token 只计一次，四个流水线 rank 的计数未经相加。发布量由窗口内 PS 已提交的更新确定。计算已完成但 PS 尚未提交的更新，按其最终回执另记为迟到。[预先冻结的测量参数](precommit/control/measurement-policy.json)

| 配置 | 窗口（秒） | W1 完成 / 发布 token | W2 完成 / 发布 token | 有效吞吐（发布 token/s） |
| --- | ---: | ---: | ---: | ---: |
| 四卡，仅 W1 | 786.26 | 768 / 640 | — | 0.814 |
| 八卡，W1 和 W2 原速 | 786.10 | 512 / 384 | 512 / 0 | 0.488 |
| 八卡，W2 每步增加 262 秒（首次，窗口后失败） | 786.10 | 640 / 640 | 128 / 0 | 0.814 |

四卡单组在截止时有 128 个已处理 token 等待裁决，之后获得采纳。原速八卡组在同一时长内，W1 的 128 个已处理 token 在截止后获得采纳，W2 的 384 个 token 在截止前因滞后一版被拒，另有 128 个在截止后被拒。两组原速 Worker 的有效吞吐低于四卡基线 39.99%。放宽到全部八步，原速 W2 的第五步获采纳，八步实际合入 128/1,024 个 token。截止窗口和完整训练的采纳率回答不同问题。[四卡计分](fast-native2/fixed-window-score.json) · [八卡原速计分](normal-native1/fixed-window-score.json) · [八卡原速完整裁决](normal-native1/verified-durable-summary.json)

八卡慢化组窗口内 W2 的一次更新滞后两版而被拒；同一窗口内 W1 发布五次，与仅 W1 的基线五次相同。两次试验的实测时长相差 0.16 秒。表中的同预算对照每个配置各运行一次，这些计数反映该严格过期策略、单机 PS 和固定窗口。控制组 W2 在窗口内也没有被采纳，因此不能把窗口内的零贡献单独归因于注入的 262 秒，或推断训练收敛效果。[八卡慢化组截止快照](precommit/records/slow-native1/window.json)

## 慢化组的检查点超时与独立重跑

第一次慢化试验在观察窗口关闭 2,150.83 秒后终止。W1 已裁决八步，W2 已裁决七步，全局版本 12，最后一次完整持久化仍为第 0 步。原生训练程序在作业成功退出时才写完整的 rank JSON。此次保留了两名 Worker 的原始 rank-0 SFT 及发布回执行，并将全部 15 个贡献的 ID 和摘要与 PS、Master 记录逐条对齐。固定窗口中 W2 有一个正在计算的后续步骤。[失败原始状态](slow-native1/jobs/slow-native1/state/master.json) · [失败前的窗口复核](slow-native1/failed-attempt-window.json)

在该原生版本的对齐检查点实现中，先到的 W1 在第八步通过 `async-checkpoint` 等待其他 Worker 到达同一检查点。PS 的 `_wait` 用角色 I/O 等候上限 1,800 秒；Worker TCP socket 使用相同上限，进程组等待上限为该值再加 60 秒。先到的 Worker 等待超过半小时后 PS 报告 `async checkpoint drain timed out`。独立恢复作业 `slow-native2` 使用新的 job ID 和数据库 schema，仅将三个角色的 I/O 等候上限设为 7,200 秒。这个角色参数也适用于普通 I/O。两次作业的外层更新裁决上限均为 300 秒，检查点写出后的 release 等候上限均为 1,800 秒，Worker 整体运行上限均为 43,200 秒。启动与退出回收超时分别为 180 和 65 秒。重新进行独立固定窗口采集与计分。[原机源码位置及两份角色配置](recovery-timeouts.json)

恢复作业成功完成两个 Worker 各八步。其 786.10 秒观察窗口内，W1 完成并发布 896 个 token，W2 完成 256 个 token；W2 的两次更新均滞后三版被拒，另有一步在截止时仍在计算。该窗口有效吞吐为 1.140 个发布 token/s。两次慢化尝试的采纳计数分别为 W1 五次和七次、W2 零次和零次。固定窗口内的系统吞吐有明显的次间波动。恢复组按自身窗口独立计分，保留与原始作业不同的角色等候预算。[恢复组固定窗计分](slow-native2/fixed-window-score.json)

完整八步中，W1 八次全部获采纳，贡献 1,024 个 token；W2 前三次被拒，W1 完成其八次更新后，W2 的后五次均获采纳，贡献 640 个 token（640/1,024）。最终全局版本 13，两个 Worker 都安装该版本，第八步全员检查点持久化。八个 rank 的本地步数、拓扑、训练成功和注入延迟逐一核对；W1、W2 的全部 16 项原生回执与 PS 和 Master 的决策摘要一致。成功试验的 PS 结果中保留了角色退出阶段的 `async report requires a running enrolled PS` 诊断，角色失败字段为空，Master 完成态和清理均已确认。[完整八步核对](slow-native2/verified-durable-summary.json)

北京时间 2026-12-10 18:27:50，`mx-smi` 确认 C500 卡 0–7 均无显卡进程，专用训练与观察容器均已退出，启动器退出码为 0。随后实验主控执行 `pg_ctl -w stop`，专用 PostgreSQL 16.10 实例返回 `server stopped`。[实机资源释放记录](cleanup.json)
