# 华为 910B2 原生异步训练

三组作业在主机 `PJ910000110017` 的同一训练容器中依次执行。CPU Master、单个 CPU PS 与 PostgreSQL 16.10 和 NPU Worker 位于同一物理机。一个 Worker 使用 0–3 号 NPU，两个 Worker 分别使用 0–3 和 4–7 号 NPU。每组只有一次运行。远端作业目录为 `/assets/paper-huawei-20261210.MPCzYP`。

## 配置与计量

模型为确定性随机初始化的四层 tiny Qwen3，172,672 个参数。Megatron 使用 TP4/PP1/DP1 执行真实前向、反向和优化器更新。权重传输为 FLOAT32 TCP，序列长 32，microbatch 和梯度累积均为 1。每个 Worker 完成 64 个本地优化步，每步提交一次，每次 32 个监督 token。固定的 512 行合成数据在双 Worker 作业中按偶数与奇数行分配。单 Worker 对照使用同一数据的偶数行，逐数组核对了快 Worker 的输入。各组复用初始模型与策略，`maxStaleness=0`、`serverLearningRate=0.5`、`stalenessDecay=1.0`，共同检查点在第 0 和第 64 步。

单 Worker 同步校准先用现场安装版本运行 12 步以选取延迟。除首周期外，读回完成到下一次读回完成的中位间隔为 0.142 秒。正式作业使用 `9c22017` 以及优化步起止时间戳，减速组还让第二个 Worker 的每个 rank 在真实 optimizer 完成并同步后等待 1.6 秒。故其步骤时长包括这段人工等待。每组在首次观察到 Master 进入 RUNNING 且持久化 genesis 后开始测量，已验证三个窗口的初始决策序号均为 0。终点根据同一台机器上 PostgreSQL 的查询快照确定。系统速率的分母是两次数据库查询的实际时间差。

| 约 10 秒观察窗 | 快 Worker 已发布 / 已计算 token | 第二 Worker 已发布 / 已计算 token | 全局发布 token/s |
|---|---:|---:|---:|
| 仅快 Worker | 1120 / 1120 | — | 111.90 |
| 两个原速 Worker | 672 / 704 | 0 / 704 | 67.20 |
| 第二 Worker 每步加 1.6 秒 | 832 / 832 | 0 / 128 | 83.14 |

原速组中，两 Worker 各有 32 个窗口内已计算 token 在截止后才决策，快 Worker 的这次更新获接纳，第二 Worker 的更新被拒。完整作业中，两个原速 Worker 各处理 2048 个 token，第二 Worker 的 64 次更新全部被拒。减速组的第二 Worker 也处理了 2048 个 token，11 次被拒、53 次被接纳。全部 53 次接纳都发生在快 Worker 已经提交完第 64 次更新之后。这个次序来自全量决策账本。单次窗口可看到额外 Worker 带来的净速率变化，无法单独归因于 PS、网络或计算争用。

## 原始证据

- [同步校准](sync-pilot.json)记录每轮监督 token、优化步与相邻读回间隔。校准样本使用非均匀 mask，其速率只用于设定延迟。
- [结果与完整作业统计](measurement.json)包含实际窗口时长、迟到更新的归类、快 Worker 最后一次决策位置，以及第二 Worker 的首次和末次接纳。
- [计算曲线及参数形状](profile.json)用于补充逐步回放。减速组的步时已经包含人工延迟。
- [压缩原生回执](native-receipts.json.gz)包含 Worker 计时和终态、PS 统计、数据库前沿快照与完整决策、模型配置及实际张量形状。对每个逻辑更新，Worker 回执和 PS 聚合列均已与数据库中的 decisionDigest 比对。各 rank 报告的最终版本与 Master、PS 一致。三组均为 SUCCEEDED，确认清理，PS role 退出成功。原生 PS 的协调线程在最终停机时均记录了“async report requires a running enrolled PS”诊断，原文保存在结果中。

## 事后 CPU 回放

回放使用 `c44d0b1`，在本机 macOS、PostgreSQL 与 TCP 上按正式训练的模型张量形状、H=1、32 个 token/步以及 64 步运行。参考同步 pilot 的首步耗时 0.9170 秒，之后采用该 pilot 后 11 步耗时的中位数 0.04518 秒。减速组选定的额外 1.6 秒只加在第二 Worker 上。每个 TP4 Worker 在回放中对应一个传输 rank。三组均由持久化 genesis 触发 10 秒观察窗，且通过全局版本验证。该实验在真机运行之后执行，平台、链路、传输 rank 数与真机不同。

[回放结果](cpu-replay.json)记录三种配置的实际误差和各 Worker 贡献比例。[回放原始证据](cpu-replay-receipts.json.gz)保留每组输入、逐步回执、PS 决策与观测窗。原速双 Worker 组中，真机是 Worker 1 独占窗口内的发布，回放则是 Worker 2 独占。仅凭这次回放无法预判哪一个 Worker 会被持续拒绝。
