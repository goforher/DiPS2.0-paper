# 已运行作业的同步间隔 H

本报告只读取沐曦宿主机留存的作业。H 是一个 Worker 连续完成多少个本地优化器步才提交一次完整模型。Megatron 的梯度累积次数控制该本地步内部包含多少个 microbatch。设备 rank 数决定承载同一 Worker 的并行规模。三者均有独立证据字段。

## 留存频率与分母

枚举 `/data/di-ps/jobs` 的 298 个直接子目录，200 个有可读 `master.json` 且 200 个 jobId 互异。代码在原输入目录只读，由宿主机 `sudo -n` 读取已留存的全部 rank 记录（其中部分目录只允许 root 读取），没有因当前账号的目录权限人为丢弃样本。下表的完整 PS 要求 PS 无失败、版本依次 1 至 steps/H、末版本一致、每轮全员有正数贡献。完整 rank 再要求每个声明的 Worker 的预期所有 rank 都有连续步号、实训 baseVersion、每 H 步一次的封口和返回版本，末 rank 版本和本地步号正确。PASS 列另要求留存统一验证器 PASS。此目录是留存的实验、开发、验收及长训练集，不能代表各种 H 在生产用户中的流行程度。

| H | 配置数 | 完整 PS 与全员贡献 | 全部预期 rank 核实 | 同时有原验证器 PASS | 已核全部 rank 且本地步≥128 |
|---:|---:|---:|---:|---:|---:|
| 1 | 73 | 52 | 52 | 48 | 0 |
| 2 | 8 | 7 | 7 | 7 | 0 |
| 4 | 61 | 43 | 41 | 40 | 1 |
| 5 | 9 | 8 | 8 | 7 | 0 |
| 16 | 17 | 5 | 5 | 5 | 0 |
| 32 | 2 | 0 | 0 | 0 | 0 |
| 64 | 30 | 12 | 12 | 12 | 12 |
| 合计 | 200 | 127 | 125 | 119 | 13 |

H=4 的两份 PS 全程成功但本机少一个 Worker 的全部 8 个 rank，目录为 `backend-legacy-bridge-8s4-20261104-r7/r8`。分母门槛均在 `audit-recipes.py` 与 `frequency.json`，逐作业基线、监督 token 和缺项见 `history-index.json`。≥128 是本次审计用于区别极短验收与长负载的描述性门槛，不能当作 Di-PS 定义。通过全 rank 的 H=64 实际本地步预算为 128、256、320、512 或 2,368 步，12/13 是针对这 13 个留存长作业。

## 可以回到源记录的真实配方

| 运行目录，位于 /data/di-ps/jobs | 实际完成的边界 | 训练工作量与可比性 |
|---|---|---|
| qwen25-7b-real-3node-20261021-1635 | H=2，4 个本地步，各 Worker 在第 2、4 步提交，PS 发布 v1、v2 | 同一 Qwen2.5-7B-Instruct 和本次 HF SHA `2f159060…`，7,615,616,512 个参数。沐曦和昇腾两个 Worker 各自 TP2/PP4/DP1、MBS1/GA1、seq64。每轮 128+128 监督 token，合计 512。是同 checkpoint 的真实短验收点。 |
| qwen3-8b-oldps-redpajama-512-20261020-004342 | H=64，512 个本地步，在 64、128、…、512 步提交；PS 发布 v1 至 v8 | 两种硬件各承载一个 TP1/PP4/DP2 Worker，MBS1/GA1/seq4096。每轮各 524,288 监督 token，全程 8,388,608。覆盖旧初始化的 Qwen3-8B 与长上下文，用来支撑跨模型运行配方。 |
| llama31-8b-fullwiki2-generalization-all8-2368-20261012-223900 | H=64，2,368 本地步，在第 64 至 2,368 步每 64 步提交；37 个连续 PS 版本 | 两 Worker 均 TP2/PP4/DP1/seq64；沐曦 MBS1/GA8，昇腾 MBS2/GA4，但真实同步间隔同为 64。每轮各 32,768 监督 token，合计 2,424,832。 |
| bf16-native-optimized-32s16-20261103 | H=16，32 步，两次更新 | 两 Worker 均 TP1/PP4/DP2、MBS1/GA32/seq4096。每轮 4,194,304+4,194,304 监督 token。此处 GA32 显然与 H16 不同。 |

原始小证据 `selected-evidence.json` 保存每个选定作业的 Master/验证器/PS 结果和两个 rank0 文件 SHA、逐 Worker 全部同步步号和版本、每轮实际监督 token、所有 rank 的核对结果，以及原作业留存的 runtime identity。每个作业区分 `master.json` 意图、`runs/worker{1,2}/training/rank-*.json` 执行和 `runs/ps0/result.json` 应用。旧运行没有可唯一绑定 Di-PS 源提交的字段时，不能把当前提交日期当其执行版本。

## 原生默认、脚本与本次选择

本机仓库 `/home/ailab/fzg/git/Di-PS-Distribute-3nodes` 提交 `bd4c787c18240215ad84a7c34615bc1ec734442f` 中，`example/megatron-platforms/cluster.py:394` 与 `example/multi-model/cluster.py:442` 给出 CLI 默认 H=1，`docs/guide/training-configuration.md:102–103,171` 同时区分总步数与同步间隔。实际后端 `src/di_ps/training/tp_run_worker.py:799–800` 在优化器步计数能被 `stepsPerSync` 整除时调用 `synchronize_round()`。默认值本身不能证明实际作业用了 H=1，独立 H=1 基准和正式 B/A 六组之前已经核对每次本地步与 3 次发布。

`docs/guide/long-run-recipes.md:58,107,139` 数次给出 H=64；`docs/guide/quickstart.md:108` 示例中的 H=5 另外存在 8 个留存全 rank 实跑。旧启动器 `/data/di-ps/legacy-3dps-r8/start_worker.sh:10` 同时写入 `TRAIN_ITERS=128`、`SYNC_STEP=64`；`/data/di-ps/run32/refactor_run_r3.sh:21` 写入 32 步、H16。后两项在此只记录脚本明示内容，与前面的实测分母分开。部署配置的 H32 在本批数据中没有一份完成预期 PS 预算。

本轮选择 H=64 作为有跨模型长训记录的实配点，H=181 作为事前预测的区分点。在上述 200 份历史配置里没有 H181 记录。H2 对同一 Qwen2.5 checkpoint 有直接证据，但本机留存的是 4 步短验收。补检 /data/di-ps 的其他非权重、非环境目录（最大深度 8，排除本次审计证据）未找出另一份 Qwen2.5-7B 训练 Master；这不能排除其他主机、已清理路径或未以 Master 格式保存的训练。
