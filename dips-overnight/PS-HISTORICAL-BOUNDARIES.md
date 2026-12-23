# 历史三个生产作业的 PS 服务边界

同一沐曦单机、Qwen2.5-7B-Instruct、339 个 canonical 张量和 7,615,616,512 个参数，BF16 单个 Worker 的每轮上行和下行各有 15,231,233,024 字节。h16-a2 一个八卡 Worker、每轮权重 1；h128-b2 和 h128-b3 各两个四卡 Worker，每轮权重 0.5、0.5。每个 Worker 有四个真实正字节传输 rank。三组均完成三次更新。每一个实际读回终点按最后一个正字节 Worker rank 的本地安装返回取值。

## 九次生产更新

墙钟单位为秒，发布列为毫秒。上传和回读取所有正字节 rank 的共同跨度；聚合与应用取 PS 内部收据。legacyNorm 是聚合的一部分。发布间隙从整个 aggregate_uploads 返回的观测点到递增 PS 版本的观测点。收据在 layout-profile/jobs/{作业}/runs/ps0/result.json，时钟在同作业 ps-events.jsonl 及 runs/worker*/training/rank-*.json。

| 作业 | 发布 | 上传窗 | legacyNorm | 聚合总计 | 含 clip 的应用 | 返回至发布，ms | 回读窗 | clipScale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| h16-a2 | 1 | 9.629 | 15.399 | 48.590 | 27.021 | 0.149 | 13.564 | 0.213254 |
| h16-a2 | 2 | 7.492 | 77.793 | 111.064 | 26.189 | 0.140 | 12.949 | 0.376126 |
| h16-a2 | 3 | 7.298 | 55.268 | 90.997 | 27.900 | 0.164 | 11.817 | 0.768939 |
| h128-b2 | 1 | 12.516 | 30.235 | 85.056 | 34.887 | 0.171 | 14.747 | 0.216872 |
| h128-b2 | 2 | 10.979 | 26.395 | 79.018 | 30.365 | 0.161 | 13.537 | 0.264549 |
| h128-b2 | 3 | 7.323 | 24.864 | 76.001 | 26.618 | 0.128 | 14.152 | 0.292573 |
| h128-b3 | 1 | 61.788 | 46.403 | 95.673 | 32.938 | 0.172 | 14.041 | 0.216872 |
| h128-b3 | 2 | 10.952 | 27.357 | 78.693 | 27.898 | 0.183 | 13.969 | 0.264549 |
| h128-b3 | 3 | 8.592 | 25.928 | 82.529 | 27.322 | 0.137 | 14.417 | 0.292573 |

## 实际执行的边界和数值

以下生产源码均相对于 layout-decision/source-bd4c787/src/di_ps，对应提交 bd4c787。historical-boundaries.json 同时保存文件 SHA256。

1. **接收并准备候选权重。** distributed/ps.py:143–151 选择本 Worker 的 FP32 uploads 或统一 current。:244–249 接纳 stream，:255–285 枚举本 rank 的 canonical view，调用 communication/wire.py:340–396 的 stream_cpu_tensors。上传对每块先收字节并检查哈希与有限性，再把 BF16 解包至相应 FP32 候选区间。socketReceiveAndVerifySeconds 内已经包含 receiveWaitSeconds、verifyHashSeconds、finiteCheckSeconds。installSeconds 另计。以一个 rank 为单位，接收校验与安装串行，多个 rank/Worker 并发。h128-b3 v1 两个 Worker 的首头至数据完整分别为 60.239/59.643 秒；每个 rank 的接收并校验 19.29–25.15 秒、安装 30.02–37.77 秒。训练窗与此轮上传重合 1.54 秒。历史记录没有可分别归因给物理 I/O、缓存和调度的计数。
2. **接纳贡献和就绪。** distributed/ps.py:329–347 要求该 Worker 传输 rank 集齐、所有 Worker 提交 token、没有活跃传输。以提交 token 归一化，按 Worker 顺序调用 aggregate_uploads。layout-profile/tools/ps_observed.py:41–44 在 commit 函数原语句后记录接纳和新版本，:50–82 在请求解析后、传输接纳/完成后和整个聚合方法两侧记录时钟。9 轮最后一个接纳到开始服务为 0.031–0.061 毫秒。h128-b3 v1 首末两个贡献接纳相差 2.142 秒，这个先到者等待期与上传可以重叠。
3. **PS 工作区。** training/tp_run_ps.py:450–474 建立/复用 FP32 upload-reuse 工作区，第一贡献的上传存储同时作为输出。各轮使用 lazy、默认页面策略，没有 background preparation，workspacePreparationSeconds 均为 0。workspaceInitializationSeconds 只计工作区初始化与相应检查；它不覆盖网络解包、未来首次触页或每块的候选差分。
4. **裁剪用的 legacyNorm。** training/tp_run_ps.py:477–487 围绕 training/legacy_ps_norm.py:27–53 的 weighted_norm 记录单个墙钟。依次遍历各 Worker 与各原始张量，FP32 current 减 FP32 上传，CPU Torch 对每张量取二范数，将各张量范数聚合并平方。最后用 binary64 组合各贡献平方范数与权重平方，取平方根，决定后续 clip。双 Worker v1 的两个实际 legacyCandidateSquaredNorms 都为 42.522735595703125，clipNorm=4.611005074585319；改取诊断字段 weightedCandidateSquaredNorm 的平方根会得到约 4.6301。输入浮点、原始张量边界和 Worker 顺序均影响严格复算。
5. **NumPy 聚合的第二遍差分及范数。** training/numpy_shard_numerics.py:464–480、:525–565 把第一个贡献用作输出。第一份差分必须赶在覆盖上传前算好，其成本在 :538–543 计入 promoteCurrentSeconds，随后第一份的 difference 分支只 pass。h16-a2 v1 的 differenceSeconds 只有 0.024 秒。其余贡献在 :546–557 差分，:558–565 按 canonical 分组做 candidateNorm、按固定次序分别乘加、计算 aggregateNorm，归约树见 :221–251。这里的 candidateNorm、aggregateNorm 与上述 Torch 的逐张量 legacyNorm 均是实做的不同工作。6 个互斥子阶段都在 aggregateSeconds 内，实测聚合总计减去 6 项之和余 0.020–0.022 秒。
6. **clip 与应用。** training/tp_run_ps.py:505–533 在 apply_started 后，调用 algorithms/updates.py:102–138 的 clipDecision；本配方 scale=min(1,1/(norm+1e−6))。training/tp_run_ps.py:411–444 分块计算 FP32 g=aggregate×scale、v=0.9v+g、current=current−0.8×(g+0.9v)，检查有限性。随后释放 lease。标量 clip 没有单独的历史计时；clipDecision 和释放都已进 applySeconds。原始总服务近似 aggregateSeconds+applySeconds，9 次剩余 0.00004–0.00030 秒，另有 workspace 初始化及读钟等微小间隙。
7. **发布和读回。** distributed/ps.py:347–366 取得候选并写 receipt，递增版本后才允许读；三组为单 PS，未产生多 PS 全局发布等待字段。发布到首个下载请求头 v1 为 1.591/0.321/0.335 秒，v2/v3 均在 7.3–9.0 毫秒之间。Worker 的 training/canonical_exchange.py:94–100 待 binding.install 返回再标完成，backends/megatron/parameter_io.py:85–95 在有 DP 时做参数广播，等待设备并调用主权重刷新。PS 发完最后一个真实下载，到正字节 rank 最后回装完成在单 Worker 为 0.121–0.208 秒，双 Worker 为 0.003–0.009 秒。PS 发送区间和 Worker 接收/安装区间重合。

三组整进程 cpuSeconds / 服务墙钟为 0.9971–1.0050，实际 PS 最终报告 cpuAffinity 均为 0–159。容器设置 OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1，配置 normThreads=12 经 training/tp_run_ps.py:136–138 调 training/legacy_ps_norm.py:16–24 的 torch.set_num_threads(12)，另一配置 normWorkers=12 传给聚合工作区及可用的 native 核。冻结源默认路径没有 libps_norm.so，正式收据出现上述 6 个子阶段。整体 CPU 秒无法推断每个内部阶段的实际活跃线程数或系统节流。

## 同 H 原生 CPU Emulator 的误差

以下为生产实际减去当时已封存 Emulator 同 H、同布局、同发布轮次的秒数。模拟仅各一场，两个 H128 双 Worker 生产作业共用同一份模拟预测。完整六子项逐项误差位于 JSON 的 actualMinusEmulator.phases。产生模拟 PS 的仓库是 /home/ailab/fzg/git/simulation，提交 73a811dc，分别查 src/di_ps/training/tp_run_ps.py:508–517 和该仓的 legacy_ps_norm.py。场景为 nativeKernel=false、legacyAggregation=separate。

| 作业 | 版本 | 上传 | legacyNorm | 聚合总计 | 应用 | 回读 |
|---|---:|---:|---:|---:|---:|---:|
| h16-a2 | 1 | −0.10 | +2.96 | −3.51 | −10.01 | −0.36 |
| h16-a2 | 2 | −1.83 | +65.06 | +63.67 | −0.07 | −1.28 |
| h16-a2 | 3 | −0.84 | +42.73 | +43.69 | −2.17 | −3.03 |
| h128-b2 | 1 | −1.77 | +5.80 | +5.16 | +8.15 | −2.17 |
| h128-b2 | 2 | +1.17 | −93.27 | −94.55 | +4.70 | −2.01 |
| h128-b2 | 3 | −2.77 | +0.61 | −1.25 | −0.14 | −4.56 |
| h128-b3 | 1 | +47.50 | +21.97 | +15.78 | +6.20 | −2.88 |
| h128-b3 | 2 | +1.14 | −92.31 | −94.87 | +2.23 | −1.58 |
| h128-b3 | 3 | −1.50 | +1.67 | +5.28 | +0.56 | −4.30 |

## 对独立 CPU 回放的约束

三个生产 recipe 都标 noFullSnapshotOrStateDigest=true，PS 目录只留 result.json。标量 norm、clipScale、权重和阶段收据可以复算；同一规范 checkpoint 的初始权重与历史 Worker 每轮更新后的候选是不同输入。单/双 Worker 的候选值、完整 velocity、轮间 PS 内存状态无法从这些收据逐元素还原。确定性共享候选可以比较两套实现的状态与成本，实测长尾是否重现须由各自的独立样本判断。

应分别保留从真实 wire header 到 PS 可用候选的窗口，以及从准备好的候选到发布后的窗口。测试同一轮时要还原 initial current、velocity 与所有上传缓冲；连续比较三轮要把 v1/v2 产生的 master 和 velocity 带入下一轮，且每轮重填 upload0。每次把实际取用的候选、正式规范张量长度和权重顺序绑定到输入指纹，避免用已被当成输出的 upload0 重算。记录真实轮次的 clip scale、候选范数、输出和动量的指纹；采集每阶段进程 CPU/墙钟并把本机 CPU/cgroup/NUMA 记录与受控输入一并保存。在基线结果完成前不选择干预。

## 复算

在 ps-service-audit 下执行以下轻量命令。输入使用上一轮已完成的原始 rank、PS 和模拟收据，输出中列有每项输入 SHA256。

```sh
python3 -B tools/recompute_history.py --out /tmp/dips-history-recheck.json
cmp historical-boundaries.json /tmp/dips-history-recheck.json
```
