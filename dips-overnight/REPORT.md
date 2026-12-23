# Qwen3-32B 三平台训练已按三小时预算停止（2026-12-11）

16:55 复查沐曦收集的[结束摘要](qwen32-three-20261211-r6/closeout/training/summary.json)，r6 状态为 `BUDGET_STOPPED`。PS 发布 v1 至 v13，每个版本均有三方共 24 个 rank 的完整回读记录。三个 Worker 均使用 v13 训练至 224 步，最后 loss 分别为沐曦 1.95911、昇腾 2.18672、昆仑 2.76058。第十四轮进入聚合后截止，未发布 v14。三 Worker 退出码均为 0，Master 和 PS 在收尾时为 137。[PS 事件](qwen32-three-20261211-r6/closeout/training/collected/biren/ps-events.jsonl)中唯一完成的模型快照为 v1，[最新快照记录](qwen32-three-20261211-r6/closeout/training/collected/biren/MODEL-SNAPSHOT-LATEST.json)也指向 v1。

---

# Qwen3-32B 三平台连续两轮全局同步通过（2026-12-11）

北京时间 08:58:20，r6 的 Master 在壁仞确认 v2，状态 RUNNING。两轮各由沐曦、昇腾、昆仑贡献 2048 个监督 token，每轮 24 个 rank 全部回读。三方最近完成的训练步均使用 v2，步数分别为 48、48、45，loss 分别为 3.05808、3.39743、2.70324。任务随后按三小时上限继续运行，预算截至 11:20。

08:17 从原始 checkpoint 重启，三方各用 0–7 号卡，TP8、H=16。验收输入及逐文件 SHA-256 已核对。[两轮验收与原始数据](qwen32-three-20261211-r6/monitor/verification/20261211T005820-1796950700265229565/verification.json)。

---

# r5 已重启但再次被外部停止：需先协调昆仑资源（2026-12-10）

北京时间15:03:13从固定原始checkpoint重新启动三平台训练，CPU Master/PS在壁仞。启动前24卡均确认空闲，沿用r4全部修复、H=16和原16:33:16截止；这不是恢复Adam/RNG状态的断点续训。三Worker均完成16步，末步loss为沐曦3.35652137、昇腾2.39098811、昆仑2.66602397，随后进入首轮上传。**本轮尚未完成任何全局同步，训练当前已停止。**

15:14:20昆仑sudo审计记录另一条`docker stop --time 25 q32-three-20261210-r5-kunlun`，15:14:47容器退出137，早于本任务预算截止。随后昆仑0–3号卡被`GuoWang-Qwen-Deploy-Matrix-20261210`中的4个vLLM Worker占用，PID→cgroup→容器ID已交叉核实。原TP8训练需要0–7号卡，当前八卡条件不成立；尚未停止或修改该独立服务。详情与原始审计见[本次中断诊断](qwen32-three-platform-20261210/restart-r5-failure/DIAGNOSIS.md)。

15:19按精确ID及任务标签清理了本任务r5残留容器，释放沐曦和昇腾设备、壁仞CPU PS，相关回执在`qwen32-three-platform-20261210/restart-r5/R5-OWN-CONTAINERS-STOPPED.json`。继续前需要明确昆仑资源优先级并避免另一部署流程再次回收训练容器。没有把本次中断归因为模型、OOM或设备故障。

只读[验收脚本](qwen32-three-platform-20261210/diagnostics/verify-r5-sync.py)已实现：核查v1/v2各3×2048监督token、每版本三方各8个rank回读、Master RUNNING/version≥2，以及三方实际用v2继续训练；保存原始输入与SHA256，并拒绝缺rank、错版本、停止或陈旧状态。实际结果为未通过，证据见`diagnostics/r5-verifier/20261210T071521-1796886921353277299/`，没有生成PASS。

历史r4证据也已补齐：只完成v1全局闭环；第二轮仅PS发布v2，Master仍为v1且无v2下载。[时序复算](qwen32-three-platform-20261210/diagnostics/r4-ps-closeout/R4-PS-CLOSEOUT.md)与[14:41外部停止审计](qwen32-three-platform-20261210/restart-diagnosis/DIAGNOSIS.md)均保留。以下旧状态是当时观测，终止来源及最新状态以本段为准。

---

# 三平台训练已中断：完成32步与v1闭环，昆仑容器137退出（2026-12-10）

截至北京时间14:53左右的只读核查，当前训练不在正常运行。三方均完成32个本地步骤；首轮PS上传、v1回读、使用v1继续训练已通过，`FIRST-SYNC-GATE-PASS.json`存在。第二轮等待PS期间昆仑任务容器于14:42:00退出，ExitCode=137，Docker标志OOMKilled=false；整体summary=FAIL，且昆仑停止导致自动收集未完整完成。

137本身不能证明OOM或人工停止，当前没有找到终止来源。该退出早于计划16:33:16截止；昆仑独立deadline日志为空，Docker事件查询该时间窗未返回可归因记录。最后Worker子日志停在成功第32步，没有Python异常栈；不得据此推断驱动故障或确定人为终止。未盲目重启任务。

三方最后成功步骤loss：沐曦2.38124466、昇腾2.97693253、昆仑3.00473785；三方输入不同，不作为精度排名。每方32步共4096监督token，合计12288消费token；v1闭环已确认，不能把第二段全部计入已应用更新，需另查PS发布记录。

新增原始证据接收至 `qwen32-three-platform-20261210/interruption/`：首轮验收、退出摘要。昆仑容器状态由只读docker inspect确认：StartedAt=2026-12-10T06:01:28.811184802Z，FinishedAt=2026-12-10T06:42:00.287909256Z，OOMKilled=false，ExitCode=137。停止容器的主机挂载日志仍在 `/tmp/q32-three-20261210-r4-kunlun-jobs/q32-three-20261210-r4/`，已直接读取progress与worker.log。

---

# 三平台32B长训已开始：各16步，CPU PS在壁仞（2026-12-10）

核查时间：2026-12-10 14:17:05，北京时间。当前r4三个Worker均已完成16步，loss和梯度范数有限，正在等待壁仞CPU PS的首轮结果；尚未确认v1回读及第17步。**自动截止：2026-12-10 16:33:16，包含本轮启动、重试和收尾，不重新延长三小时。**

| Worker | 已完成步数 | 最近loss | 最近本地步时（秒） | 状态 |
|---|---:|---:|---:|---|
| 沐曦 C500 ×8 | 16 | 3.35652137 | 3.0139 | WAITING_PS / v0 |
| 昇腾 910B2 ×8 | 16 | 2.39098811 | 2.8845 | WAITING_PS / v0 |
| 昆仑 P800 ×8 | 16 | 2.66602397 | 5.1010 | WAITING_PS / v0 |

这是一条最新步骤的记录，不是稳态均值或端到端吞吐；三方输入分区不同，loss不能直接作硬件精度排名。每Worker每步128监督token，16步各2048，总计6144实际消费token；首轮未发布，不能把这些计为已应用全局更新。当前全部version0，FIRST-SYNC-GATE-PASS尚不存在。

r4恢复了之前遗漏的沐曦小页环境设置，已越过r3第二步OOM并连续完成16步。该观测支持本配置在当前条件下恢复本地训练，不等于已证明驱动内部根因、三小时稳定性或全局同步正确性。三平台全参训练采用BF16计算、设备FP32 Adam，每卡约8.03GiB动量暂存主存，数据等分、H16。CPU Master/PS均在壁仞。

实际输出：沐曦 `/data/di-ps/overnight-20261202/qwen32-three-platform-20261210/artifacts/verification/q32-three-20261210-r4/`，入口`train-r4.log`。各机按专属容器ID独立执行截止守护，日志记录loss、训练阶段、搬运动量、资源及PS事件。详细配方、失败与修复、复跑入口见 [QWEN3-32B-3H-20261210.md](QWEN3-32B-3H-20261210.md)；当前原始回执见 [STARTED-STATUS-R4.json](qwen32-three-platform-20261210/STARTED-STATUS-R4.json)。

---

# Qwen3-32B 三平台 r4 重试中，CPU PS在壁仞（2026-12-10）

最新状态：r4已提交，正在初始化；仍沿用北京时间16:33:16截止。三类卡各8张、TP8/PP1/DP1、同一checkpoint与等量WikiText-2分区。

r3三平台均有真实loss，但沐曦第二步OOM，因而没有形成三方全局更新。已确认r3漏带旧成功32B启动器的`MACA_SMALL_PAGESIZE_ENABLE=1`，当前TP8路径也不自动应用native PP4 profile里的该设置。r4只恢复这一沐曦环境变量，core、8.03GiB/卡主存动量和配方不变；效果待连续训练实测，不提前报告修复成功。

昇腾先前CANN路径缺失已修复并在实际设备验证，r3已连续6步；昆仑r3已连续8步。样本分区不同，loss不可当作硬件精度排名。当前实际输出为沐曦 `/data/di-ps/overnight-20261202/qwen32-three-platform-20261210/artifacts/verification/q32-three-20261210-r4/`，入口 `train-r4.log`。详情与各次失败证据见 [QWEN3-32B-3H-20261210.md](QWEN3-32B-3H-20261210.md)。

---

# Qwen3-32B 三平台任务 r3 已提交，截止16:33:16（2026-12-10，北京时间）

按用户新授权，CPU Master/PS在壁仞，沐曦C500、昇腾910B2、昆仑P800各8卡、各一个TP8 Worker。r3已提交并正在初始化；截至本次更新尚未确认三个Worker的首步loss，不能报告首轮PS验收通过。所有重试沿用13:33:16开始的三小时总预算，不延长截止。

模型65GB已由沐曦直接传至壁仞，全量长度/SHA验证通过，总计88.09秒。三个Worker数据各6565条、840320监督token，固定WikiText-2，互不重叠；独立validation64条。每卡约8.03GiB动量暂存主存，FP32 Adam计算仍在设备上。

启动前两次失败已保留：r1为本轮PS观测脚本argv包装漏传`-m`，已CPU检查修复；r2为新容器覆盖PYTHONPATH丢失CANN `tbe`，已恢复厂商路径，并在昇腾0卡实际BF16运算通过。两者均发生在首步训练前，不能算作模型数值失败或硬件故障。原工作树、模板及其他任务容器未改动。

本次任务根：沐曦 `/data/di-ps/overnight-20261202/qwen32-three-platform-20261210`；实际脚本 `source-r3/example/qwen32-three-platform-3h/run.py`；输出 `artifacts/verification/q32-three-20261210-r3/`；入口日志 `train-r3.log`。详细配方、复跑命令和边界见 [QWEN3-32B-3H-20261210.md](QWEN3-32B-3H-20261210.md)。

---

# Qwen3-32B 三平台三小时任务准备中（2026-12-10）

用户新授权三种卡并明确CPU PS放壁仞。已确认沐曦8×C500、昇腾8×910B2、昆仑8×P800均无设备进程；壁仞主存余量约1.82TiB。新三小时预算将从本轮首次设备作业启动计时，包含验收与收尾；现在尚未报告训练开始。

训练数据已等分为每Worker6565条、840320监督token，原19697条末尾丢弃2条并留存行ID。32B完整权重正从沐曦直传壁仞，完成后逐文件哈希验证。上轮故障已读取：16步成功后，首次控制group广播建连失败；本次增加集体预热，尚待H16回读及第17步验证。详细说明见 [QWEN3-32B-3H-20261210.md](QWEN3-32B-3H-20261210.md)。

---

# 完整 MoE 核验：权重全量校验与旧加载最小修复通过（2026-12-11）

18,867 个 HF 张量、305.32 亿参数经转换及独立逆校验逐值一致。旧 `251747b` 真实加载函数在 attention 输出投影 shape 上失败；仅修改一行公式（+1/-1）后完整加载通过。此计数不含转换器、配置和通用前提，不能当作总适配成本。两版三步训练/三轮生产PS/第三步实际v2仍未完成，本轮未启动GPU，正文未改。[本轮结果及边界](moe-full-pair/resume-20261211/STATUS.md)。

---

# 完整 MoE 配对准备：先验证已有 sequential 路径（2026-12-10）

Qwen3-30B-A3B-Base 完整配对尚未通过，正文继续不改。核查确认旧 `251747b` 和新 `215c5c6` 都已有 sequential MoE；此前 grouped 部件的 127→15 行不能算部署这个 checkpoint 的总成本。主实验改为优先复用两版已有 sequential 路径，保留旧版零改模型/PS 核心通过的可能。

已锁定官方完整 checkpoint revision `1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9`、核对国内镜像的 shard SHA，并归档两版 clean 源码及厂商依赖。权重下载后仅在沐曦 CPU 上转换和全量逆校验；GPU 尚未启动，C500 0–7 仍属于另一项已授权作业的资源分配。三步完整训练、三轮生产 PS、第三步实际使用 v2 和全部必要补丁计数仍是缺项。详见 [证据门槛与恢复检查](moe-full-pair/PROOF-GATES.md)。

---

# 适配成本证明：组件回归通过，完整模型结论暂不入文（2026-12-10）

**原始写作门槛尚未达到，正文与 PDF 本轮未修改。** 本轮在沐曦完成了两组真实四进程 CPU 回归，证明所测 grouped-expert 参数边界的数值正确性，也检出新版仍需修改一处 Worker 共享逻辑。尚未完成同一完整 checkpoint、实际训练后端和生产 Worker–Master–PS 的配对，不能将下面的局部补丁数写成“接入完整新模型的工作量降低”。[机器可读结论](moe-pair-proof/PROOF-STATUS.json)。

## 本轮实际验证了什么

采用更接近同功能的历史边：旧 `dlhetero 251747b→b2406ee` 和新前驱 `Di-PS-Distribute 215c5c6→af940b0`。两侧父版都已有 sequential experts，新增需求均包括 grouped expert 的 `weight1/weight2` 布局。新前驱已经分离 native views 与 transport，但尚未形成后来统一的 model-adapter 注册接口；不能把结果归给之后才建立的全部接口。

实验使用**合成 native state**：保留 48 层和每层 128 experts，hidden/intermediate 缩至 32/16。每个 expert 都执行共同夹具中的 SwiGLU FFN 前后向与 SGD 更新；它不是完整 Qwen forward、router 或语言模型训练。旧侧调用从冻结源码 AST 提取的生产导出/回装函数，使用真实 Gloo gather/scatter/broadcast；`parallel_state` 由夹具映射到这些实际进程组。新侧调用原生 `native_bindings`，通过夹具复制到其共享存储 views；另行调用历史 `replica_group` 并实际广播 rank 标记。PS 部分是旧生产 `_single_tensor_sgd` 的三轮 Nesterov 数值重放，使用一个贡献、buffer=1、lr=0.8、momentum=0.9，并与显式公式逐位核对，**不是生产 PS 服务或 RPC**。

运行拓扑分别为 **PP2/EP2/EDP1** 和 **PP1/EP2/EDP2**，各四个 CPU 进程。二者三轮的全局候选、PS FP32 及回读投影 SHA256 完全一致。每轮覆盖 **18,432 个 expert 张量、9,437,184 个元素**；有 EDP 副本时，下表的本地更新计数按独立专家去重。

| 两个拓扑均通过 | 第 1 轮 | 第 2 轮 | 第 3 轮 |
|---|---:|---:|---:|
| FFN 步骤使用的安装版本 | v0 | v1 | v2 |
| 本地 SGD 实际改变的元素 | 9,436,638 | 9,436,585 | 9,436,473 |
| BF16 发布投影相对前版改变的元素 | 4,227,951 | 4,242,779 | 4,255,206 |
| 两侧完整 expert 候选、PS 数值、回装比较 | 逐位一致 | 逐位一致 | 逐位一致 |

初值本来即可精确表示为 BF16；每个本地 expert projection 都断言存在非零梯度及实际权重变化，排除了“只有初次量化改变、没有训练更新”的弱通过。回读是 BF16 投影后升回 FP32 写入原生存储，其摘要是 FP32 投影字节，不能称作截获的 BF16 线缆帧。第 3 个 FFN 步骤之前，实际 native storage 逐元素等于独立保留的 v2 投影。两个组件运行内部墙钟约 28.73 / 34.99 秒，不作训练性能对比。

## 一个改变结论的负控

两侧父路径都在预期位置失败：旧导出把 grouped 名字当成 `local_experts.<id>`，触发 `IndexError`；新绑定寻找不存在的 `local_experts.0.linear_fc1.weight`，触发 `KeyError`。旧父 PS schema 缺少两个 grouped expert shape。gate/up 交换以及错误 EP/PP 偏移也都被完整键值检查捕获。这是组件父路径负控，不是整套生产作业撤回补丁重训。

**新版仅加 13 行布局补丁仍不能保证正确回装。** `215c5c6:src/di_ps/training/tp_run_worker.py::replica_group` 只识别 `.experts.local_experts.`，把 `.experts.impl.weight1/weight2` 当成普通 DP 参数。真实广播标记在 PP2/EP2/EDP1 下从应有 `[0,1,2,3]` 变成 `[0,0,2,2]`；在 PP1/EP2/EDP2 下从应有 `[0,1,0,1]` 变成 `[0,0,0,0]`。只把 predicate 改为 `.experts.` 后，两组都恢复正确分组。历史 `af940b0` 正是这项修改，原始负控和修复输出均已保存。这直接排除了“此次接入完全不改 Worker 共享逻辑”的说法。

## 代码计数能支持到哪里

| 隔离的历史功能块 | 增删量 | 本轮验证范围 |
|---|---:|---|
| 旧 grouped 导出、回装与分派 | +120/-2 | 原函数在两组 Gloo 拓扑完成全量 expert 往返 |
| 旧 expert PS shape 支持 | +5/0 | 执行 `get_param_shapes` 检查两种 shape；保留的两行模块级配置传播未单独执行，不能说五行逐项最小必要 |
| 新 grouped native views | +11/-2 | 原函数生成正确 canonical views，共享存储安装与后续 FFN 使用正确 |
| 新 Worker expert 副本判定 | +1/-1 | 实际 broadcast 负控与单谓词修复通过 |

上述部件分别合计 127 与 15 行增删，**不构成完整接入成本配对，也不据此计算节省比例**。新侧还涉及 `models/megatron_qwen.py::build_model` 的 grouped 启用、`BF16GroupedExperts` 的 23 行可微 BF16 边界、backend selector 从 CLI/Master/Worker 到 build/bindings 的传播、`models/runtime.py` 的公共协议扩展、准入检查，以及 checkpoint 格式/验证。它们没有在这个直接调用函数的夹具中执行，不能藏在“复用依赖”里。旧侧的真实模型几何、完整转换器、厂商后端和启动器也未纳入。两种实际镜像均能发现 `grouped_gemm` 包，且 Torch 均报告 `2.4.0+metax3.0.0.3`；包发现不等于算子可运行或二进制相同。

因此，本轮最窄结论是：**布局与传输分离允许用较小的 native-view 实现覆盖已测试的 grouped 参数转换，但新布局还触发了 Worker 分组规则的修改。完整新模型接入成本的大幅降低仍未证明。** 接下来只有完整权重/转换、真实 GroupedMLP 与 Qwen 训练、生产服务往返以及全部接入补丁闭合，才允许将完整模型成本结论入文；本轮不以缩小合成回归替代这些验收。

## 复核与现场

沐曦目录：`/data/di-ps/overnight-20261202/moe-pair-proof-20261210`。原工作树、既有容器和其他用户进程未修改。初查 GPU0 被服务占用；本轮全部作业为禁网、无 GPU device、6 CPU/16 GiB 上限的临时容器，结束后自动删除。首次 `--standalone` 因容器 hostname 解析等待，在数值执行前停止；保留其日志与脚本。独立评审后、首次数值结果前保存 [计划修订](moe-pair-proof/PLAN-AMENDMENT-1.json)，改用显式 127.0.0.1 rendezvous、加强实际更新检查，再完成两组回归。

- [事前计划](moe-pair-proof/PLAN.json)、[部件回归脚本 v2](moe-pair-proof/boundary_regression_v2.py)、[隔离 CPU 启动器](moe-pair-proof/run_cpu.py)。
- [PP2/EP2/EDP1 原始结果](moe-pair-proof/results-v2-pp2-r1/RESULT.json)、[PP1/EP2/EDP2 原始结果](moe-pair-proof/results-v2-edp2-r1/RESULT.json)；同目录逐 rank 文件记录输入版本摘要、FFN loss、实际更新计数与回装检查。
- [旧补丁与计数](moe-pair-proof/legacy-variant-counts.json)、[新布局补丁与范围](moe-pair-proof/variant-counts.json)、[新增 Worker predicate 补丁](moe-pair-proof/variants/modern-replica-only.patch)。
- [离线复核脚本](moe-pair-proof/recheck_results.py)、[复核结果](moe-pair-proof/RECHECK.json)、[证据包](moe-pair-proof-evidence.tar.gz)、[SHA256 清单](moe-pair-proof/SHA256SUMS)。Mac 执行 `python3 dips-overnight/moe-pair-proof/recheck_results.py`；它不启动训练。

在沐曦新建运行编号复跑：

```bash
cd /data/di-ps/overnight-20261202/moe-pair-proof-20261210
python3 run_cpu.py --pp 2 --tag replay-pp2-001
python3 run_cpu.py --pp 1 --tag replay-edp2-001
```

以下保留此前候选筛选和历史研究记录。

---

# 更强适配成本案例筛选（2026-12-10）

**选定的补测候选是 Qwen3-30B-A3B-Base，但本轮没有找到可替换正文、证明更大工作量降幅的严格历史配对。** 旧版原始提交明确引用该 Base checkpoint；不要换成同名 Instruct 或 Qwen3-Next。当前正文保留经过同机运行验收的 Qwen2.5 部署增量 **26 vs 2 行增删**。这里没有新增训练、GPU 使用或平台接入结果，也未改变远端工作树。

| 候选与精确历史 | 已核实的代码增删 | 为什么不能写成更大的前后成本降幅 |
|---|---|---|
| 旧 `dlhetero 251747b→b2406ee`，Qwen3 MoE | 3 个生产文件，**+211/-11（222 行增删）**；收发模块 +133/-2，PS 配置 +62/-7，补丁入口 +16/-2 | 同时加入 30B-A3B、235B-A22B，扩展 grouped-MLP 的 EP 收发，还混入补丁生命周期和运行参数。父提交已有 MOE_TEST 与 sequential-MLP EP 支持；这不是从零建立整个 MoE 家族 |
| 前驱 `Di-PS-Distribute 9f24283→215c5c6`，新版路径的首次 Qwen3 MoE 实现 | `src/` 18 文件 **+1132/-288**；同时建立后端、模型布局、并行和协调路径 | 属于一批能力建设，范围与旧提交不一致；不能把全量差异算作单模型成本，也不能据此反向宣称新版更贵 |
| 三机仓 `ee3f1ee→3fe7505`，统一适配器注册 | 新增 `models/adapters/qwen3.py::_adapter`，注册 Dense 和 MoE；父版的 `megatron_qwen.py` 和 `qwen_runtime.py` 已处理 MoE | 是既有能力移入接口，不是“几行代码首次接入 Qwen3 MoE”。不能把现有适配器的长度或后续零改动与旧版 222 行相除 |
| 新版 GLM-4-9B-0414 `5dae97c→5410a88` | 9 个生产文件 **+177/-15（192 行增删）**，涉及 adapter、公共事实接口、bindings 和 sandwich norm | 结构差异更明显，但新版也扩展了接口；缺少旧版同目标实现，不能作为大幅降本对照 |

**为何仍选 30B-A3B-Base。** 它同时考验模型几何和真正不同的专家权重布局，比已支持家族中的 checkpoint 部署更能检验解耦。旧版 `3dps/param_server/client/megatron_send_recv.py::get_send_state_dict_ep_using_grouped_mlp` 在导出时按专家维 gather，再把 `weight1` 从分组布局重排；`recover_local_state_ep_using_grouped_mlp` 在回读时执行反向切分和 scatter。PS 的 `common/config.py::get_param_shapes` 同时新增两个专家权重形状，并把注意力输出投影宽度从 `hidden_size` 修正为 `head_dim * num_attention_heads`。新版当前 `bd4c787:src/di_ps/models/adapters/qwen3.py::_adapter/facts` 从 checkpoint 配置声明 `MoETopology`、head geometry 等事实；但通用 backend 和布局支持已由前序开发承担。源码支持“职责转移与复用”的解释，尚不支持“首次支持成本从 222 降到 0”。

**旧提交的范围核对。** 两个型号共用的 grouped-layout 收发和 PS shape 支持为 **+126/-3（129 行增删）**，这是归因子集，不是经过删减运行验证的最小补丁。222 行中，两个型号各有 10 行几何赋值，另外有 22 行形状注释、8 行配置空行、PS 阈值/保存频率/lr/momentum 的 +4/-4、通用补丁入口的 +16/-2。收发模块还包含日志和独立 helper。不能把所有行都归给 30B，也不能仅删去这些行便称余数为“最小必要补丁”；那需要同条件执行验收。

**补测缺项与验收。** 当前核查材料尚未给出本机完整的 Qwen3-30B-A3B-Base checkpoint、其转换产物与权重一致性记录，也没有本目标的新旧版同配方三轮 PS 运行。最有价值的补测是固定同一完整 Base checkpoint、厂商 Megatron/grouped-GEMM 能力、输入与可共同支持的并行拓扑，分别记录从原始基线到加载、三步训练、三轮 PS、第三步实际使用 v2 的补丁，并检查所有专家和 router 的导出/回读覆盖。通用 gather 修复及已有 backend 实现单列；这测量的是受控接入增量，不能冒充历史开发工时。此前库存没有发现完整目标权重不等于断言今天整机绝无该权重，本轮没有重新全盘扫盘或下载。

原始证据与离线复算：

- [旧原始补丁](adaptation-case-search/old_moe_patch.patch)、[精确父子提交及原始命令](adaptation-case-search/commit-checks.json)。旧源为本机 `daimeng-3dps-mx:/root/workspace/dlhetero`；前驱为 `/home/ailab/fzg/git/Di-PS-Distribute`；三机仓为 `/home/ailab/fzg/git/Di-PS-Distribute-3nodes`。
- [前驱历史](adaptation-case-search/predecessor-moe.json)、[新版接口形成前的 MoE 证据](adaptation-case-search/moe-origins.json)、[前驱首次实现补丁](adaptation-case-search/new_origins_patch.patch)、[接口提取的相关三文件补丁](adaptation-case-search/new_interface_patch.patch)。最后一份只含指定三文件，不是该提交总量。
- [重算脚本](adaptation-case-search/recompute.py)、[重算结果](adaptation-case-search/recomputed.json)、[逐块归因](adaptation-case-search/selection.json)、[SHA256 清单](adaptation-case-search/SHA256SUMS)。执行 `python3 dips-overnight/adaptation-case-search/recompute.py`，只读取本地证据；它核查 Git 计数与源码事实，不执行训练或声称数值验收。

**论文边界：现有实测支持“接入变更更集中、已支持能力可复用”；更大幅度的首次家族/平台接入成本下降仍没有匹配证据。本轮没有用更大的混合提交替换正文对照表。** 以下为此前训练和诊断的历史记录，本轮未更新其运行状态。

---

# Qwen3-32B 动量主存暂存：三步与三轮 PS 验收通过，长训随后退出

最新已读取的沐曦状态（2026-12-08 03:08:59，北京时间）：`RUN-STATUS.json` 为 `TRAINING_FAILED`，长训于 02:55:54 报退出码 1，运行 997.50 秒。其后两次读取长训详细报错的 SSH 请求均因自动审批超时未执行；**退出原因尚未读取，不能判断仍是显存不足，也不能报告长训稳定**。原预算截止仍为 07:33，未延长。

已验证：`SMOKE-HOST-PASS.json` 记录八 rank 完成三步、PS v1/v2/v3、第三步使用 v2，loss 为 2.7735407352 / 3.0089592934 / 2.7819011211。三步验收总耗时 1967.04 秒，包含初始化、PS 处理、模型快照和回读，不是纯 GPU 计算时间。

只读评分脚本 `tools/qwen32-score-host.py` 已在沐曦执行，输出 `HOST-MOMENTS-SCORE.json`：新旧首步 loss、gradNorm、token 数和 baseVersion 完全一致；完整 v1 模型快照文件条目及 SHA256 一致。小规模 GPU 回归也验证参数、主权重和两组动量逐位一致，但实际 32B 没有完整优化器状态 oracle。

每卡实际主存动量 8.03046 GiB，三步全 rank PyTorch 分配峰值最大 53.5651 GiB，保留峰值最大 58.7852 GiB；这些不是设备总显存读数。稳态第 2/3 步各 rank 的 optimizer wall 最大分别 2.2502 / 2.1529 秒；H2D 最大 1.3908 / 1.2849 秒，D2H 最大 0.5177 / 0.5115 秒，各分项最大值可能来自不同 rank，不能直接相加当作同一 rank 路径。实际第 3 步完整本地训练耗时 3.6280 秒。原实现只完成一个冷启动步骤，无连续稳态基线，不能据此宣布卸载性能收益。

证据目录：沐曦 `/data/di-ps/overnight-20261202/qwen3-32b-performance-20261208`，其中 `jobs/smoke-host` 保留成功验收，`jobs/long-host` 保留退出现场。Mac 已接收补丁、源码哈希和小规模回归证据于 `qwen32-host-evidence/`；实际三步与评分原始 JSON 尚待 SSH 恢复后接收。

待恢复的只读检查：读取 `jobs/long-host/runs/worker1/worker.log` 的异常末段、`training/progress.json`、PS/Master 日志和 `LONG-HOST-PLAN.json`，定位失败后才决定最小修复。不得覆盖原作业目录、重置预算或重新下载 checkpoint。

---

# Qwen3-32B 主存暂存动量方案：数值回归通过，开始八卡三步验收

2026-12-08 02:06 左右（北京时间）：用户授权采用主存只存储、GPU 完成 Adam 更新的方案。隔离副本 `qwen3-32b-performance-20261208/source-host-moments` 仅修改 `training/device_sharded_adam.py`，按参数选择每 rank 至少 8 GiB FP32 动量放在 pageable 主存，每 4M 元素分块同步传入 GPU，使用原 functional AdamW 更新，再同步传回。权重、主权重、梯度和其余动量仍在 GPU；标量步数管理沿用原实现。未修改冻结基线，未重置原 07:33 预算截止时间。

小规模 C500 GPU 回归通过三步、每步两次梯度累积，覆盖混合主存/显存动量、尾块、裁剪与模拟 PS 参数安装。模型参数、FP32 主权重、FP32 两组动量逐位相同；207 次 Adam 调用的参数、梯度和动量计算张量均为 CUDA FP32。证据 `HOST-MOMENTS-REGRESSION-PASS.json`，补丁 `host-moments.patch`，哈希 `HOST-MOMENTS-SOURCE.json`。这是小规模优化器回归，不等同于真实 32B 全量优化器状态校验。

真实八卡作业使用新目录 `jobs/smoke-host`，保留原 OOM 作业。三步、三轮 PS 上传回读和第三步使用 v2 全部通过后，监管器才允许 `jobs/long-host` 启动。当前不能报告真实 32B 修复成功。搬运耗时及 GPU Adam 耗时单列在各作业的 `optimizer-host-metrics/rank-*.jsonl`；同步分块计时本身会带来额外同步，最终须以端到端训练耗时判断。

---

# Qwen3-32B 短测在第二步反向传播显存不足，正式长训尚未启动

2026-12-08，北京时间：最新现场核查确认 RUN-STATUS 为 BLOCKED_OR_FAILED。完整权重已下载校验，8 卡首步完成（loss=2.773540735244751），首轮 PS 发布 v1、保存模型快照且 8 个 rank 下载完成。随后第二步反向传播在 `training/device_sharded_adam.py:141` 的 `_reduce_scatter` 中分配 BF16 gradient 失败：rank 2/5/6 报 `torch.OutOfMemoryError`，申请 64 MiB 时设备空闲为 0。尚不能将物理显存占用全部归因于单个张量或碎片；需核对持续驻留状态与峰值。此次并非一小时超时，监管器的泛化错误消息不能作为具体诊断。

原始日志：沐曦 `/data/di-ps/overnight-20261202/qwen3-32b-performance-20261208/jobs/smoke/runs/worker1/worker.log:107`、`:149`、`:193`。三步验收未通过，未生成 SMOKE-PASS，正式长训未启动。原预算截止时间仍为 2026-12-08 07:33（北京时间），重试不得重置预算。首步 2.0816 秒仅是局部训练计时，不能作为端到端吞吐；首轮 PS aggregateService 342.5127 秒、另有模型快照 177.7793 秒，需分开报告。

---

# Qwen3-32B首步成功，正在保存首轮PS模型快照（2026-12-08 01:44，北京时间）

最新实测：第1步本地更新成功，128监督token，loss=2.7735407352，gradNorm=5.1804428101，记录的本地步时2.08156秒。八rank上传已完成，PS首轮服务342.51267秒（aggregate215.85426秒、apply126.65823秒），PS本地版本已至v1。当前Worker仍为v0／WAITING_PS：同步模型保存正在进行，临时文件已写约83.7/131.0 GB，mtime仍在推进；尚未完成快照校验与v1回读。保存为本次额外记录功能，其耗时独立列出且包含在端到端请求窗内。仍处三步短测，正式长训尚未放行。

以下保留前次状态。

# Qwen3-32B上卡初始化记录（2026-12-08 01:36，北京时间）

最新核查：全部权重下载及SHA256校验完成，后台状态为 `SMOKE_RUNNING`。01:33开始本机八卡短测；C500 0–7均已有本次Python进程，每卡约24 GiB进程显存，八rank均确认使用沐曦FlashAttention。当前仍未看到首步loss或完成的PS轮次，不将容器／模型初始化成功当作训练验收通过。正式长训待三步三轮验收通过后自动开始。六小时总预算硬截止为北京时间07:33，包含短测、间隔与清理。

以下保留提交时记录。

# Qwen3-32B六小时流程提交记录（历史状态）

八张 C500 已重新确认为空闲；原资源占用阻塞已解除。固定官方32B权重正在以64路双国内镜像分段下载，提交采样约26.17/61.04 GiB（含未完成分段）。后台程序等待完整SHA校验，再进行三步三轮PS验收，通过才启动新版单Worker长训。所有角色在沐曦本机；首次上卡起六小时硬上限包含短测和清理。真实WikiText-2输入、loopback配置及CPU快照回归已准备／检查。此状态不代表GPU训练已经开始。

详细配方、验收门槛、产物及实时查看命令见 [QWEN3-32B-6H.md](QWEN3-32B-6H.md)，提交证据见 [QWEN3-32B-START-STATUS.json](QWEN3-32B-START-STATUS.json)。实时阶段以远端 `RUN-STATUS.json` 为准；以下为此前准备与已完成实验记录。

# Qwen3-32B性能实验：首次准备记录（历史状态，2026-12-08）

文献补充：已核查六篇生产运行／集群分析及相关系统研究论文的实际评估指标与图表位置，形成 [OPERATIONAL-PAPER-METRICS.md](OPERATIONAL-PAPER-METRICS.md)。建议扩充全局质量进展、更新采用与数据覆盖、尾部与排队、规划成本、可靠性及资源代价。本次仅文献与实验设计，未新增训练结果或更新设备状态。

当前阻塞：沐曦八卡均有存活进程，完整32B权重尚未定位，多卡型资源范围尚待确认。已找到本机WikiText-2素材及Worker均分入口。未启动训练或限速，未改变原工作区/历史profile。具体控制变量、loss/token口径、同步阶段和恢复条件见 [QWEN3-32B-PERF-PLAN.md](QWEN3-32B-PERF-PLAN.md)。

以下保留此前已完成结论。

# PS CPU 内核诊断（2026-12-03）

**已定位执行路径，具体Linux内核原因仍未定位。** 本轮仅在沐曦10.201.6.9使用CPU，完成两次生产运行栈诊断及一次有明确线索后的单因素验证，每次三轮；没有第四次、GPU、其他H、其他机器或替代栈新作业。所有结果使用同规模合成输入，不能替代历史训练输入复现。

同一v1、同一数值与观测设置，范数墙钟128.73对25.32秒，额外调用线程system CPU约98.37秒；其中约98.20秒落在np.subtract产生差分结果的右值区间。本次单因素结果支持：临时差分输出的分配与页面复用策略影响范数的系统态成本。 三轮请求窗和及连续请求墙钟都低于两个对照，但干预只有一次独立作业，不能宣称稳定端到端收益。

三项均通过原全量oracle及额外严格对照：每项四版各7,615,616,512元素的FP32主权重、动量，每项32份实际BF16接收摘要和三轮clip均与三个旧生产重复相同。计算profile的378项冻结检查保持通过；H16/H128结论未改。

| 作业 | 三轮norm秒 | 三轮PS服务秒 | 三轮请求窗和秒 | 连续请求墙钟秒 | PS峰值GiB |
|---|---:|---:|---:|---:|---:|
| diag-b1 | 192.765 | 448.269 | 516.658 | 617.812 | 118.14 |
| diag-b2 | 84.613 | 330.703 | 401.834 | 500.121 | 118.14 |
| scratch-c1 | 65.497 | 316.324 | 385.044 | 484.427 | 116.11 |

请求窗和从每轮首次上传到最后CPU安装ACK分别计时后相加；连续请求墙钟从首轮首次上传到第三轮最后ACK，另含轮间整版SHA、协调与等待。二者都不含首次上传前的初始化/v0校验及最后安装后的独立oracle。norm已包含在PS服务内，不可再次相加。

相对较快的diag-b2，单次scratch验证三轮PS服务降低4.35%，请求窗和降低4.18%，连续请求墙钟降低3.14%。这些是三项已观测作业的差，不是稳定加速比；不以慢对照diag-b1的极值放大收益。完整[逐轮表](PS-KERNEL-ROUNDS.md)、[事前判据评分](PS-KERNEL-SCORE.md)、[数值回归](PS-KERNEL-NUMERICS.md)、[采集与复算](PS-KERNEL-REPLAY.md)均附后续原始路径。


详见 [PS-KERNEL-DIAG.md](PS-KERNEL-DIAG.md)。以下保留上一轮PS服务、布局、模型和硬件结论；仅更正旧PS摘要的运行栈归属。

# Di-PS：CPU PS 服务验证已完成（2026-12-03）

仅使用沐曦 10.201.6.9 的 CPU；本轮未上卡。历史完整候选/状态缺失，负载是明确标注的同规模合成数据（339 张量、7,615,616,512 元素）。九项独立启动的作业共完成 27 次生产 PS 更新及完整数值验收。三对中 3/3 对的四版 FP32 参数、动量和 BF16 实际回读全部逐位相同；组内重复出现 SHA 差异：无。

**CPU 单独运行时也出现了范数慢段；这次运行栈替换未显示整体交换收益。** 两次替代运行栈作业 runtime-b1/runtime-b2、同一第 3 轮输入状态下，范数墙钟从 24.60 增至 55.49 秒；已覆盖区间的调用线程 Linux 内核态 CPU 增加约 30.04 秒，用户态只增加约 0.70 秒。完整参数、动量和回读逐位相同。具体内核子系统仍未定位，不能把它直接归因为 NUMA、THP 或缺页次数。

唯一干预是替换 PS 的 Python/Torch/NumPy/BLAS 组合。三对纯 PS 服务变化分别为 **+0.08%、+6.92%、−4.27%**，未通过预登记的范围与极差判据；包括上传、本地发布和 CPU 回读的请求窗却三对均变长，分别为 **+7.95%、+25.58%、+5.73%**。增加主要落在 PS 下行打包，尤其一轮回读达到 69.48 秒。不能只凭第三对聚合/应用变快，就判定整体交换有收益。

**暂不建议为这项干预追加八卡验证。** CPU 单独运行已观测到范数及打包慢段，下一项最值得做的验证是沿这两个调用取得临时数组分配/释放与 Linux 内核调用栈，区分额外内核态工作的来源。本轮没有继续改变内存策略或实现。将结果外推到完整训练仍缺历史真实候选、连续 FP32 状态和对应阶段 CPU 记录；已有计算 profile 与 H16/H128 结论保持原样。

可写入论文的一句话：**在本机同规模合成负载下，相同 PS 代码与逐位一致的更新结果仍出现数十秒的阶段耗时变化；布局预测需要固定运行环境并报告 PS 服务的重复波动，不能只依据一次聚合测时或忽略回读打包。**



单位为秒，中位 [最小, 最大]；每项为三轮之和：

| 组别，各 3 次独立作业 | 三轮 PS totalSeconds | 对应外层调用 CPU | 三轮上传窗之和 | 三轮回读窗之和 | 三轮请求窗之和 |
|---|---|---|---|---|---|
| 生产栈，单 Worker | 237.68 [236.08, 238.03] | 237.03 [235.53, 237.46] | 22.22 [21.02, 23.92] | 36.00 [35.67, 36.93] | 296.08 [294.18, 297.76] |
| 生产栈，双 Worker | 328.16 [328.16, 335.21] | 327.55 [327.45, 334.50] | 24.49 [24.38, 24.57] | 42.85 [42.73, 43.29] | 396.19 [395.55, 402.61] |
| 替代栈，双 Worker | 335.47 [314.14, 350.87] | 335.17 [313.96, 350.18] | 27.06 [26.85, 28.00] | 77.75 [71.92, 117.69] | 434.62 [418.91, 496.73] |

详见 [PS 服务结论](PS-SERVICE.md)、[历史时间边界](PS-HISTORICAL-BOUNDARIES.md)、[数值复核](PS-NUMERICS.md)及[复跑命令](PS-REPLAY.md)。本轮 CPU 数据没有回填冻结计算 profile。H16/H128 中位仍为2×4较快，两点均未通过原波动判据。

下方保留此前布局和适配审计结论。

# Di-PS 沐曦单机实验：本轮结果（2026-12-03）

可写入论文的限定结论：独立测量的冷启动、回装后首步与连续内部步 profile 能准确预测本地计算；在本次两个事前选点中，尚未证明当前 Emulator 的额外服务估计比简单同步分摊更可靠地选择布局。两点均未通过预登记重复波动判据，不能宣称已验证稳定胜者。

设备已于2026-12-03 05:49:52（北京时间）确认释放。

本轮仅用沐曦 10.201.6.9 的 C500 0–7：独立计时6项、封存前原生Emulator4项、两个新H的正式布局12项均完成。每个H下两布局各交替三次，每次三轮本地更新与PS交换；Master/PS均在本机。后续结果未回填封存预测。

八卡回装后首步0.721秒、连续内部步0.899秒；四卡两组内部步0.485/0.491秒。源码同步边界与独立事件对账支持这不是仅提交异步任务的计时。旧profile分摊与新profile分摊仅更换计算输入；相同新profile下Emulator的PS服务估计另行评分。

| H | 1×8中位token/s | 2×4中位token/s | 中位较快 | 超出波动 | 旧分摊选择 | 新分摊选择 | Emulator选择 | Emulator中位错选损失 |
|---|---|---|---|---|---|---|---|---|
| 16 | 27.820 | 29.019 | 2×4 | 未超过 | 1×8 | 1×8 | 1×8 | 4.13% |
| 128 | 147.275 | 164.697 | 2×4 | 未超过 | 1×8 | 2×4 | 1×8 | 10.58% |

H=181继续仅作诊断，H=64维持近似持平。两个新点是针对频繁同步与方法分歧事前选定，不能将命中率推广到任意配方或H。详见 [完整新点结论](PROFILE-LAYOUT-DECISION.md)、[独立计时](PROFILE-TIMING.md)、[事前计划](PROFILE-PLAN-BEFORE-RUN.md)、[复跑命令](PROFILE-REPLAY.md) 与 [证据包](layout-profile-evidence.tar.gz)。

下方保留此前模型、硬件适配审计原文；本轮没有改动其结论与边界。

# Di-PS 沐曦 C500 平台化证据审计

**论文结论。** 对沐曦 C500 上 Qwen2.5-7B-Instruct 的 BF16 因果 GQA，重构把注意力算子的选择从厂商模型 spec 和 Transformer Engine 的运行时分派移入公开的硬件 provider 接口。在同一个厂商编译扩展、同一张卡和相同输入下，两版前向及三个输入梯度逐位一致。历史提交不足以量化首次接入整个平台节省了多少工作量。

## 硬件需求配对表

| 审计项 | 旧版实际路径 | 新版实际路径 |
|---|---|---|
| 触发及共同验收 | 两版均取真实 Qwen2.5 作业的形状，BF16、因果自注意力、28 Q 头/4 KV 头、head_dim 128、序长 64、batch 1、dropout 0。用相同 Q/K/V 和上游梯度比较输出及 dQ/dK/dV | 同左。CPU FP32 参考的既有门槛为逐元素 rtol=atol=0.02，同时检查两路实际输出的位型 |
| 冻结版本 | 旧 Worker 镜像 eeaa671f，dlhetero master@1c9eebb 加已冻结改动，厂商 Megatron mx/master-0.12.0@46db178e | Di-PS feat/megatron-bridge-integration@bd4c787c，镜像 912c1213，原生 MCore 0.12.0@d580efc。实际完整训练用冻结快照加上轮观测点。本次不使用仓内未提交的训练修改 |
| 修改位置、实际执行者 | 实际启动器同时指定 `--attention-backend flash`、`--use-flash-attn` 与 `--spec mindspeed_llm.tasks.models.spec.qwen3_spec layer_spec`。spec 第 41 行将 core_attention 设成 TEDotProductAttention。厂商 fork 的 `megatron/core/extensions/transformer_engine.py:656,804` 进入 TE，由其选 FlashAttention，调用 varlen 入口 | `src/di_ps/backends/megatron/decoder.py:262–264` 将 core_attention 设为 PlatformFlashAttention。`platform_flash.py:17,21` 从该 rank 的 active_hardware 取 flash_factory，将模型的 SBHD 转为 BSND。`platform/builtin_hardware.py::_flash` 返回 `platform/flash_ops.py::CudaCompatibleFlash`，直接调用 fixed-length 入口 |
| 外部依赖 | 厂商 MACA Torch 2.4.0+metax3.0.0.3、TE 1.10.0+8304d73.maca3.0.0.5、FlashAttention 2.6.3+metax3.0.0.3torch2.4、C500 驱动和镜像。旧训练补丁另负责与 PS 交换 | 使用相同厂商 Torch 和 FlashAttention 库。两个镜像中 Flash Python 接口与 2,834,038,288 字节编译扩展逐字节相同，扩展 SHA-256 为 `46fa63dd2f67899e7c34bcf13d8b85c26728c6eec6b57b1deb59cba6ca22f0fd`。新版这条 Flash 路径不经 TE 调度。设备节点、驱动、镜像及厂商内核仍是实际依赖 |
| 已有真实训练 | `q25-legacy-aligned/worker.log:1069–1074` 记录形状、后端选择和运行；八个 rank 均有 Flash 选择记录。TP1/PP4/DP2，v0/v1/v2 训练，三次与 PS 交换 | `modern/r2/runs/worker1/training/rank-{0..7}.json` 分别记录 metax、platform-flash、无回退、并行角色及三轮传输。两侧训练的整模正确性仍受历史 FC1 事件限制 |
| 本轮补测 | 单卡 0，实际层 TEDotProductAttention，短测未禁用非融合后备，真实分派选中 Flash，Python 调用记录进入 `flash_attn_varlen_func` | 同一卡 0，实际层 PlatformFlashAttention，选择内建 metax 的工厂，记录进入 `flash_attn_func`。两条 Python 路径的差别不等于底层 GPU 内核一定不同 |

旧侧启动器、训练补丁与 spec 的来源、Git 状态和哈希在包内 `legacy/REPORT.md`。新侧核心定义、公共接口及设备配置文件有父子 diff。八卡实跑摘录见 `receipts/`。单层实验没有启动其他节点、PS 或完整训练；使用镜像内真实层类，完整 Worker/PS 入口由之前的八卡记录核对。运行结束确认八卡无计算进程。

## 同卡算子验收

| 值 | 比较元素数 | 新旧位差 | 相对独立 NumPy FP32 参考的最大绝对误差（两版相同） |
|---|---:|---:|---:|
| 前向输出 | 229,376 | 0 | 0.00253439 |
| dQ | 229,376 | 0 | 0.000267402 |
| dK | 32,768 | 0 | 0.000493422 |
| dV | 32,768 | 0 | 0.01152897 |

使用相同 BF16 输入和非零上游梯度。设备实际输出先对 PyTorch CPU FP32 自动微分参考逐元素校验，保存后再用 NumPy 独立展开 7:1 GQA、下三角因果掩码、softmax 及解析梯度复算。包内 `flash/{input.npz,old-outputs.npz,new-outputs.npz,numerical.json}` 可直接复验；JSON 还保存输入摘要和实际调用位置。这里证明一个训练形状的算子契约；短测从层构造入口直接执行，没有经过完整 Worker 的包隔离与训练调度；代码调用跟踪位于 Python 层，没有采集底层 GPU 指令轨迹。全模型轨迹、吞吐和其他形状需要各自证据。

## 哪些历史变更可归因

- 旧 dlhetero 的 `0ede6b1e→f8775aec` 在父提交仅有 .gitkeep 的 3dps 路径一次引入 30 个文件、+6590/−0，包含整套 Master、PS、Worker 和生成的协议代码，初始目标是 Llama3-8B。实际埋入 Qwen2.5 运行的 spec 和其上游启动模板在旧 fork 均为未跟踪文件，没有可核查的首次独立增量。厂商 fork `7094270c→da9fa559` 含本地 DotProductAttention 支持，而本次旧作业选择 TE。另两条真实厂商变化 `12cecead→5b30bb0e` 的 ASM 控制及 `bbc75806→dd545d84` 的 SDMA P2P 路径均未在选定配方触发。
- 新版 `574b847→9c84e2f` 首次引入平台 Flash 类 +72/−0。公开 provider 出现之前，实际加入昆仑的 `5f817ff→93d081d` 仍需改公共 Flash 类 +8/−1、训练协调器 +21/−1，以处理默认进程组不传 eager device_id 及子组预热。不能把这次实体硬件接入作为 provider 形成后的免改核心案例。
- `e2d3e53→3b57e3c` 抽出公开接口。原公共 Flash 类 +10/−44，另建 flash_ops.py +44、providers.py +116、builtin_hardware.py +133；这些是多平台共有成本。随后 `b87ea20→1c37c80` 又在 providers.py +24/−4，扩展设备生命周期服务和参数暂存接口，为显存/主存传输及恢复提供厂商入口。已有代码不能证明自此再无接口修改。在冻结祖先链中尚未找到第五种实体训练硬件在该接口形成后、完全由插件首次接通并达到同等验收的父子提交。
- 上述数字对应所列文件和单条父子边。单次部署、厂商 fork 移植和平台框架建设无法用一个整仓 diff 或一个人日数相互换算。`history/*.patch` 和 `history/relevant-numstat.txt` 提供直接核查入口。

## 公开 provider 的覆盖边界

正式 Worker 的 supervisor 先检查镜像身份、可见卡和任务准入；训练 rank 通过 `training/megatron_runtime.py::configure_runtime` 和 `backends/training_runtime.py` 选择设备、创建通信组并装载模型。provider 可提供设备可见性、空闲检查、设备服务、Megatron 导入前后钩子、运行时初始化、Flash 工厂、进程组参数与预热、额外环境及参数暂存。C500 内建实现核查厂商 MACA Torch，复用 CUDA 兼容 API，经 NCCL 名称进入厂商通信栈。完整作业里的 Flash 模块与短测相符。

原训练镜像没有安装外部 di_ps.hardware entry point，C500 全训练使用的是内建 provider。冻结提交的厂商硬件专项 29 项 CPU 测试已全部通过。首次复验的审计副本缺少示例和构建夹具，补齐同一提交的文件后原断言通过，三次日志均已保留。另做了一个无设备、无网络的正式 entry point 检查：将内建 metax 回调以单独包名 `audit-c500` 构建 wheel，安装到临时目录，走 `di_ps.hardware` 发现。新名字与 metax 均通过通用平台准入并给出相同可见设备环境。用同一份原厂镜像清单检查时，正式镜像的拓扑准入只接受 metax；`qwen3-native-pp4-v1` 配方同样只接受枚举名。该实验验证独立包的发现与公共分派，复用了现有回调；没有将它标记成新的实体平台或获得镜像资格。见 `public/coverage.json`。

仍有三个边界有源码和运行证据。① `platform/execution_profiles.py:17,39` 的命名配方和 MCCL P2P/SHM、MACA 页设置仍显式区分 metax/ascend。② `platform/megatron.py::validate_megatron_platform` 对非 cuda 的多主机 Worker、虚拟流水和 overlapP2P 有公共限制，原生 PP 发收由外部 Megatron 调度，链路取决于 MCCL。物理 P2P 开关与调度是否 overlap 是不同条件。③ `platform/worker_image.py::validate_worker_image_topology/validate_image_policy` 要求镜像的平台注册身份和测试限额匹配；外部插件注册成功不能替代镜像声明。前述限制中，具名配方显式枚举平台，镜像名称匹配是通用资格策略，两者归因不同。

## 首轮 PS 裁剪离线复核

| 旧组 | PS 上报平方范数 | Master 整组范数 | Master 系数 | PS 实际使用的 FP32 系数 |
|---|---:|---:|---:|---:|
| fc1-aligned-first | 2.647038221359253 | 1.626972102206812 | 0.6146383112564116 | 0.6146383285522461 |
| fc1-ceoff-first | 0.19354532659053802 | 0.43993786673863167 | 1 | 1 |

作用范围是单 Worker 组、单 PS 首轮的全部 199 个模型张量，7,615,616,512 个元素。输入是初始 PS 权重减去 Worker 候选形成的伪梯度，组权为 1，外层无上一轮动量。按冻结代码逐张量求 FP32 L2、堆叠求 L2 再平方；Master 汇总后取 `min(1, 1/(norm+1e-6))`，通过 protobuf float 下发。此处计算的是 PS 模型更新的范数，与 Worker 本地反向梯度裁剪分开。冻结入口为 `3dps/param_server/ps/server.py:446,488,631`、`master/grad_penalty.py:16,44`、`master/manager.py:864`。

两组各有 129,408 点直接入站。仅用其中 1,701 个差为非零二次幂的点和首轮实存动量就能独立反推出各自 FP32 系数。其余坐标用 BF16 候选、完整初值和动量约束反演，再验证每个发布值。aligned 有一个坐标的裁剪前 FP32 伪梯度存在两个可行值，两值均产生同样的范数和系数。缺失的是其余坐标的原始线上 payload，以及异常位置当时的逐阶段 Worker 观测。

两组至少 **5,180 个裁剪前伪梯度坐标**必然不同，全部在 `model.layers.3.mlp.up_proj.weight`，分布于 11 行、39 段。只在离线计算中用 ceoff 的 layer 3 FC1 张量范数替换 aligned 对应值，保留另 198 个张量，便逐位得到 ceoff 上报的平方范数和系数 1。这能解释触发裁剪的数值原因；这些坐标最早在哪里发生偏离没有被直接捕获。

**历史 layer 0 FC1 事件：已观测、三次重放未复现、根因未定。** 历史两组的 clip 均为 1。三次重放保留同一初值、输入和通用 gather 修复，`train_iters` 从 3 改为 1。此次定位到的 layer 3 差异没有补足历史 layer 0 的因果链。完整重算、歧义及逐点清单见包内 `clip/REPORT.md`、`clip/cross-run.json` 和 `clip/layer3-fc1-changed.csv.gz`。

## 复核入口

- 沐曦审计目录为 `/data/di-ps/overnight-20261202/platform-audit`。原工作树保持原状态。进入证据包根目录，用 `sha256sum -c SHA256SUMS` 校验，再用 `OPENBLAS_NUM_THREADS=1 python3 flash/verify_cpu.py` 重算算子表。无需设备。
- 在沐曦运行 `bash /data/di-ps/overnight-20261202/platform-audit/clip/reproduce.sh "$(mktemp -d)"` 可用只读训练快照完整重算两组裁剪。脚本已在新的输出目录独立复跑成功。
- 同卡短测使用 `flash/run.sh old` 和 `flash/run.sh new`，入口仅见卡 0，顺序运行且先检查设备空闲。复跑请在新的输出目录执行，保留原始记录。脚本、输入和结果均在[证据包](platform-audit-evidence.tar.gz)。

# 旧版 Qwen2.5-7B 首轮 FC1 异常复验

**历史 128 点异常在本轮三次单步运行中均未复现，首次出错环节仍未定位。** 同一台沐曦 10.201.6.9、C500 卡 0–7、单 Worker 加本机 Master/PS、TP1/PP4/DP2。先运行历史异常的 aligned 卡序，再运行 ceoff 原卡序，最后用原历史 Worker/PS 代码撤去本轮新增 FC1 探针再跑 aligned。每次创建全新运行目录、Master 和 PS，从相同 init.pt 启动，只发布 v1。三次退出码均为 0，结束时八卡无计算进程。没有实施修复或硬件干预。

## 坐标与 owner

从原 HF 分片读出 up_proj 第 18781 行，同时用 mmap 从冻结 init.pt 读取 fused FC1。gate 在前，up 在后，故 fused 行为 18944+18781=37725，行宽为 3584。目标列 [3456,3584) 的张量平坦区间是 [135209856,135209984)。对照另取目标前、后各 128 个相邻平坦元素，分别是同一 HF 行的 [3328,3456) 与下一行的 [0,128)。全部 384 个 HF 和 native BF16 初值逐位一致。

| 卡序 | PP0/DP0 发送者 | PP0/DP1 owner | owner 占 FC1 的区间 | 目标在 owner 内的偏移 |
|---|---:|---:|---|---|
| aligned | 卡 0 | 卡 4 | [67895296,135790592) | [67314560,67314688) |
| ceoff | 卡 0 | 卡 1 | [67895296,135790592) | [67314560,67314688) |

用历史桶记录和实测八 rank 角色先推导，再在两个采样组读取生产 optimizer 的 _get_model_param_range_map 和实际 FP32 master 长度验证。全 rank 的 PP/DP 对应见 [rank 表](FC1-RANKS.tsv)。在包内分别见 ranks.tsv、raw/*/runtime-ranks.json 与两组 fc-map-{rank}.txt。

## 两个跟踪组的逐环节观测

下表为第 18781 行第 3488 列。它在本步产生了真实更新，能区分本地训练、传输和外层裁剪。最初历史异常最大的列 3499 独立列在最后一行。完整 [逐坐标表](FC1-STAGES.tsv) 每组保留 384 个坐标，含原始 FP32 数值及对照。第三组中间环节留空，candidate-inferred 取自快照反演。

| 环节 | aligned | ceoff |
|---|---:|---:|
| HF / PS v0 / 两 DP 初次安装 | 0.000553131103516 | 0.000553131103516 |
| FP32 owner reload 与 Adam 输入 | 0.000553131103516 | 0.000553131103516 |
| owner 梯度 | −2.31197347e−7 | −2.31197347e−7 |
| Adam 输出 FP32 | 0.000562716450077 | 0.000562716450077 |
| gather 后两 DP、CPU 打包、真实 PUT 帧、PS 解码实收 | 0.0005645751953125 | 0.0005645751953125 |
| PS 实用 clip | 0.6146383285522461 | 1 |
| 裁剪后伪梯度 / 实存首轮动量 | −0.000007033977454 | −0.000011444091797 |
| 正式发布 v1 FP32，实盘复核 | 0.000563822744880 | 0.000570526113734 |
| 历史最偏的列 3499，此次初值 → Adam 输出 → 实收 → v1 | −0.046875 → −0.04688468948 → −0.046875 → −0.046875 | 同左 |

两组在前段、目标、后段各 128 个位置，从初始安装、FP32 owner、梯度、更新、gather、打包、实际 ZMQ 帧到 PS 实收的跨组位差均为 0。列 3499 的历史 aligned 候选为 +0.0289306641（由真实动量反演），历史 v1 为 +0.0683496147（实盘）。此次各组全部 384 个候选均在标准首步 AdamW 的 BF16 可达范围。

**本轮两组在被跟踪坐标上，第一次直接观察到的跨组差异出现在裁剪后的 PS 伪梯度。** Master 记录整组 norm 为 1.6269721022 和 0.4399378667，PS 实际使用上述两个系数。按各自实收和 clip 计算的伪梯度逐位吻合。实存动量和真实 SGD/Nesterov 重放亦逐位吻合 v1。前段/目标/后段分别有 27/28/23 个伪梯度、发布值及回装值不同。历史两组 clip 均为 1，且历史异常已经进入 PS 消费的候选，此次裁剪解释仅适用于本轮。整组 norm 的来源未沿其他张量追踪。

## 复现条件与证据界限

- 三组复用旧 Worker 镜像 eeaa671f、PS 镜像 47ba4f7a 与同一份已审计的 gather 补丁，保留两个 overlap 开关。对每组与对应历史组比较全部 554 个解析参数，唯一变化为 train_iters 从 3 改成 1。实际首轮四个记录输入的 rank、各两个微批的 token、label、mask 与历史记录逐项相同。完整镜像、hash 和差异在 raw/*/{inputs.txt,conditions.json}。
- 两个跟踪组在同一位置采样，设备张量的 .cpu() 读取可能改变异步执行时序。两组首步 loss 均为 3.343789。控制组 aligned-untapped 沿用历史 bias 观测，撤去所有新增 FC1 运行时观测，11 个核对文件 SHA 与原历史组一致，loss 为 3.342380，整组 norm 为 0.5267844731，clip 为 1。该组由真实磁盘动量按实际系数反演候选，复核相邻 BF16 编码及首步 Nesterov。其目标 128 点也无一越界；v1 与历史 ceoff 仅 1 个位型不同。
- 此次三组 v1 的目标 128 点与历史 aligned 均有 128 个 FP32 位型不同。原卡序采样组与历史 ceoff 的 128 点 v1 逐位一致。固定卡序足以复现实验拓扑，现有数据无法把历史错误归于某张卡、某次同步或某个传输阶段。历史可支持的最窄边界仍是磁盘初值正确、PS 用来计算首步动量的候选已经异常。本轮没有可供单因素修复验证的故障点。

## 复跑与源码

从 Mac 登录指定主机。主机目录已经含本次冻结的三个启动副本。使用新的短标签，运行脚本会在每组开始前检查八卡无进程；已有 run ID 不可覆盖。每组容器使用独立的本机网络空间。

```bash
ssh ailab@10.201.6.9
cd /data/di-ps/overnight-20261202/qwen25-pair/fc1-replay
bash repeat.sh fc1repeat01
```

CPU 复核可以使用 [证据包](fc1-first-evidence.tar.gz)。从解包目录运行以下命令，按实际 raw 记录重建逐环节表。源码切入点为 distrib_optimizer.py 的 _copy_model_params_to_main_params、step_with_ready_grads、_copy_main_params_to_model_params，megatron_send_recv.py 的 recover_local_state 和 client_send，client.py 调用 send_multipart 后的发送记录，以及 BufferManager.add_layer_state_dict、ParameterServer.step。aligned-probes.patch、ceoff-probes.patch、fc.py 留存具体增量。

```bash
sha256sum -c SHA256SUMS
python3 -B verify.py
```

# Qwen2.5-7B-Instruct 新旧版适配成本配对

**同一 checkpoint 的部署对照已完成。** 2026-12-02，两版依次在沐曦 `10.201.6.9` 的 C500 **0–7 号卡（8×64 GiB）** 上完成三轮训练、上传与回读。主配对为旧版 `q25-legacy-aligned` 和新版 `r2`。两版第 3 步都实际使用 v2，最后安装 v3。单个八卡 Worker、本机 Master、本机 PS，Master、PS 和 Worker 的服务地址均在本机，卡间并行在本机完成。旧端还完成了两组单因素对照，四次运行均退出，卡已释放。

**可写入论文。** 对已经具备底层 Qwen2 能力的这两份基线，部署同一份 7B checkpoint 时，旧版实际修改了 PS 目标几何和 Worker 启动参数，新版由 checkpoint 解析模型，只需在本机镜像配置中增加一个准入模型类型。两版均通过相同的 84 项偏置、三轮传输和 v2 后续训验收。证据支持“在已验证的加载、偏置更新和 PS 交换范围内，这个 checkpoint 的部署改动范围缩小”。物理角色对齐的旧组另有一段 FC1 权重超出正确初值下标准 AdamW 的首步可达范围，因此同等整模训练正确性尚未成立。两端完整参数轨迹仍不同，也没有同目标、同正确性标准的首次家族开发工时，无法由此次部署计数推出首次接入家族节省了多少工作量。

## 配对表

| 审计项 | 旧版 · 最终配对 `q25-legacy-aligned` | 新版 · `r2` |
|---|---|---|
| 冻结基线 | Worker 镜像 `eeaa671f…`、PS 镜像 `47ba4f7a…`。两者 dlhetero `master@1c9eebb` 含已冻结的未提交补丁。厂商 Megatron `mx/master-0.12.0@46db178e` | 三机仓 `feat/megatron-bridge-integration@bd4c787c18240215ad84a7c34615bc1ec734442f` 的 Git 快照，非当前脏工作树。运行镜像 `912c1213…`，使用镜像内 MCore `d580efc` 及 MACA 软件栈 |
| 实际首个失败 | 把转换并校验过的真实 `init.pt` 交给未改的 `3dps/launch_ps.py`，退出 1。`common/initialize.py:23,63` 拒绝第 0 层 `linear_qkv.weight`，原 Qwen3 档位期望 `(6144,4096)`，实际为 `(4608,3584)` | 真实配置和权重清单 339/339，Megatron 验证通过。随后按原镜像配置运行正式准入函数，`src/di_ps/platform/worker_image.py:159` 因没有 `qwen2` 而拒绝。标准 Worker 入口 `distributed/worker.py:223` 也调用同一函数。原始尝试停在 CPU 准入阶段 |
| 直接复用的能力 | 厂商 converter 的 `set_layer_state` 等函数、MindSpeed 层 spec、TE 的 fused QKV bias、原 PS `get_param_shapes`、原生收发及外层优化器 | Qwen2 注册适配器、`native_bindings` 的按组 Q/K/V 视图、HF 分片加载、同一 Worker/PS 协议、已有原生分布式优化器 |
| 本次部署这个 checkpoint 的实际差异 | 共享生产模块 `3dps/param_server/common/config.py` **+7/−1**，新增目标选择及 28 层、3584 hidden、28 Q/4 KV 等几何。相对已工作的 Qwen3 启动器，目标 CLI **+9/−9**，含启用 QKV bias、去掉 Q/K norm、改变宽度、词表、最大位置等。模型前向、偏置绑定、PS 更新/传输算法的目标专属改动 **0 行**。旧版原样运行未通过 | 原镜像模型名单 `["qwen3"]` 的本机实验副本加 `qwen2`，实际 diff **+1/−1**。模型目录挂载切至审计过的 HF 目录，原程序由 `config.json` 识别 qwen2；模型、训练、PS 生产算法目标专属改动 **0 行**。检查的 25 个相关本机镜像中，7 个带资格配置，均未列 qwen2。扩展只在本机该配方验证，保留原厂商文件及其他限制 |
| 真实部署成本的边界 | 实际生成一次 **15,231,298,676 B** 平坦 `.pt`，重新读盘对照全部 BF16。调用转换器、落盘和验证走了 92 行层包装、54 行汇集/核对、6 行运行脚本，共 **152 行**，其中前期审计已有代码。既有工具也可展平 TP1/PP1 原生文件。没有测出这些混合封装中最少必须新写的行数 | 标准入口直接读取 4 个 HF 分片，无需旧端的平坦 `.pt`。针对配方与观测另备启动封装。把 Qwen3 实验脚本里的 `399` 改为 `339` 属于本次验收断言 |
| 通用前提与观测 | 已验证的导出前 gather 同步 **+5/−2，2 文件**，独立于型号。实际采样在 Worker/PS 调用路径加探针，保留完整补丁。关闭融合 CE、更改 rank 排列是配对控制项 | 公共原生参数同步接口已存在。执行挂载的 531 条 Git 源码路径中，两份 runtime 入口加了观测点，共 **+10/−1**，另有观察脚本。镜像未重建，隔离源树之外的原仓未改 |
| 正确性与剩余差异 | 三轮三推三读，v2 后继续训练，最终 Worker 与其 v3 PS 转 BF16 后的 199 个原生张量、7,615,616,512 个元素逐位相同。84 个偏置均进入原始前向和重计算，每个微批均观察到非零梯度 | 全部 8 rank 都完成 D0/U0/D1/U1/D2/U2/D3。以原始 HF 分片独立计算 v0，以 PS 全量 BF16 投影独立计算 v3，四个 PP stage 在两 DP 上的整模摘要均与实际 Worker 吻合。84 个偏置的真实前向、导出、PS 入站和回装都经逐元素核对 |
| 可复核补丁 | [目标几何](qwen25-patches/old-geometry.patch) · [训练入口](qwen25-patches/old-launcher.patch) · [通用 gather 修复](qwen25-patches/common-gather.patch) | [本机镜像准入配置](qwen25-patches/new-local-profile.patch)。辅助补丁 `modern/{measurement,from-qwen3-prepare.py,from-qwen3-container.sh}.patch` 见证据包 |

上表是两次成功部署所采用的改动和真实基线上的原样失败。并未逐行撤销所有 CLI 项，因此不能把每一行都视为不可再缩减的必要算法。行数未换算成人日。完整数值可见[逐步配对表](QWEN25-RESULTS.tsv)，源码补丁、可运行检查和原始偏置数组见[配对证据包](qwen25-pair-evidence.tar.gz)。

## 相同功能如何验收

**输入和物理角色。** 同一套 4 个本地 safetensors，339 个 HF 张量、7,615,616,512 个 BF16 元素。旧端转换后由新版生产绑定逆读，逐位一致。两侧 tokenizer 文件 SHA 均为 `c0382117…87539`。数值输入采用上轮保留的 RedPajama 64-token 周期，128 行等值的 NPZ 与旧索引文档对应，NPZ SHA 为 `cbdd8b4e…e171b8b`。每个样本有 65 个 token，64 个移位标签和全 1 loss mask。旧 loader 的真实微批与新版实际喂入样本分别对照同一行。固定重复短窗口用于检查参数更新和交换，没有衡量泛化或长程收敛。

主配对均为 TP1/PP4/DP2，PP0/1/2/3 对应的 DP0/DP1 物理卡分别是 **0/4、1/5、2/6、3/7**。每个 stage 七层。每卡 MBS1、梯度累积 2，每步 GBS4、256 个监督 token。共同使用 BF16、平台 Flash、FP32 梯度归约、分布式 AdamW、恒定 LR 1e−5、β=(0.9,0.95)、ε=1e−8、weight decay 0.01、梯度裁剪 1、seed 42、零 dropout，full/uniform/1 激活重算，两个 overlap 开关均开启，融合 CE 均关闭。两份 Megatron 的原生参数分组对 bias 和一维 norm 使用 `wd_mult=0`。单 Worker 的 PS 组权、实际裁剪系数均为 1，FP32 Nesterov 使用 lr=0.8、momentum=0.9。

仍有无法以作业参数消除的实现差异。旧用厂商 Megatron、MindSpeed 层和 TE 投影/注意力，新用 MCore、Di-PS 的原生绑定和平台 Flash 接口。旧端通过 native 名字及 ZMQ 发送，新端按 canonical 名字及不同传输协议发送。两端外层优化器的 FP32 乘加舍入实现也有区别，已按各自实现独立重放。没有把所有剩余的数值差异归因于其中某一项。

**84 个 bias。** 每层 Q/K/V 分别是 3,584、512、512 个元素，28 层共 129,024 个元素。旧原生 bias 长度 4,608，按 4 个 GQA 组各取 896 Q、128 K、128 V。旧端对 optimizer 所属分片、DP0 打包、实际 PUT 帧字节、PS 解码实收、返回、两个 DP 安装，以及每个微批的原始前向和重计算逐位核对。新版核对两个 DP 的实际导出、PS 协议解码后的完整数组、按生产规则舍入的发布值及两份回装；每步每层观察实际 QKV 模块首次前向的完整偏置，同时记录 4 次调用。新版没有额外截取 TCP 包，也没有按旧侧方式逐次记录 backward。新版每轮上行及每次下行的有效模型载荷均为 **15,231,233,024 字节**。

两侧三轮各自的 84 个 bias 全部有实际更新。在统一口径“Worker 上传候选相对本步安装的 BF16 base”下，旧端每轮改变 **2,186 / 1,535 / 1,306** 个坐标，新端为 **2,187 / 1,530 / 1,301**。以各自真实入站重放全部三轮 FP32 外层更新，每端每轮的 129,024 个发布元素均与实际值逐位相同。对真实记录翻转一个 BF16 位，回归能在对应位置失败。

| 步骤及 base | 旧端训练 loss | 新端训练 loss | 旧端该权重的 HF FP32 loss | 新端该权重的 HF FP32 loss | 两端发布的 bias 不同坐标 / 129,024 |
|---|---:|---:|---:|---:|---:|
| 第 1 步，v0 → v1 | 3.343789 | 3.342757 | 3.344634 | 3.344634 | 136 |
| 第 2 步，v1 → v2 | 1.691761 | 1.711574 | 1.693414 | 1.717729 | 412 |
| 第 3 步，v2 → v3 | 0.866947 | 0.883118 | 0.870906 | 0.888056 | 543 |

HF 参考逐一加载各实现当步实际应有的完整 BF16 模型，将它升至 FP32 后用同一组 token 做 eager 前向。两端训练 loss 与各自 HF 参考的绝对差在这六次测量中最大为 **0.006155**。这是观察值，没有事后把它定为等价容差。

## 为什么不能宣称两端完整更新数值等价

除了输入、单端交换及偏置检查，又全量比较了每轮两端发布给 Worker 的 BF16 投影。v1/v2/v3 各有 **66,521,356 / 207,386,920 / 283,709,393** 个元素位型不同，共同比较分母是每轮 7,615,616,512。差异不限于 Q/K/V bias。

旧端共运行三次，以区分配方控制与模型改动。首组保留原启动器的融合 CE，loss 为 3.343789 / 1.694799 / 0.8718077。仅关闭融合 CE、保留原卡序后，loss 为 3.343789 / 1.694799 / 0.8718076，相比首组每轮完整模型仅有 **7 / 8 / 9** 个 BF16 元素不同。最后仅启用厂商现成的 `--use-tp-pp-dp-mapping`，使物理角色与新版相同，得到上表主组。相邻两次启动均从 554 个实际解析参数中验证了唯一变化。

**独立的 FC1 异常。** 两个非融合旧组之间，v1 仅有 128 个 BF16 元素不同，集中在 `model.layers.0.mlp.up_proj.weight[18781,3456:3584]`；v2/v3 已有 40,549,419 / 76,131,928 处不同。列 3499 的 HF 初值与旧原生初值均为 −0.046875。原卡序的 v1 仍为 −0.046875，匹配卡序的 v1 为 +0.0683496147 FP32，发布投影为 +0.068359375 BF16。根据实存首轮 PS 动量，后者的入站候选可反演为 +0.0289306641，能逐位复算该坐标的 v1。这里直接观测到的是快照与动量；该 FC1 段没有像 84 个 bias 一样捕获当次的 optimizer owner、Worker 线缆和 PS 入站，不能指定最早出错环节，也不能由一次运行断定 rank 映射本身必然造成异常。对两旧组的首轮 FP32 动量逐位扫过 7,615,616,512 个元素，差异也只在这 128 个位置。在正确加载初值、零初始动量、有限梯度及当前标准 AdamW 首步规则下，候选 BF16 只能落在以学习率和衰减推得的舍入区间。原卡序组 0/128 越界，主配对组 128/128 越界。相同位置在新版和旧原卡序的发布权重相对初值最大只动了 0.0000305176，旧主配对组最大动了 0.115234375。这个量级无法用正常的首步舍入解释。见 `compare/fc1-first-step-bound.json`、`compare/fc1-source-audit.md` 和 `reference/V1-ANOMALY.md`。最有价值的补验是在完全相同的主配方下，从初次安装开始对这 128 个值同步采样本地 FP32 owner、导出和实收，并复验是否可重现。

## 首次建立家族支持的成本

- **新版有两个直接的 Qwen2 父子提交。** `999097f→0113c4c` 的适配器 `src/di_ps/models/adapters/qwen2.py` +177、注册表 +9/−3，生产合计 **+186/−3**。该子提交只声明真实 checkpoint 的 255/339 键，漏了 28 层的三偏置。`a0964cf→75c22b4` 在同一适配器 **+7/−3**、测试 +7/−5，补齐偏置并声明 `qkvBias=True` 后达到 339/339。两条边的 Qwen 生产改动机械合计 **+193/−6**。中间 `b04dcf2→b25056c` 为 GLM 建立了公共 fused QKV 偏置绑定（该绑定文件 +12/−0），随后由 Qwen 复用。未把这笔共用工作或中间整仓变化算入 Qwen 专属开发量。
- **旧端已有外部家族能力。** 厂商仓 `0d89fc4→d28e26ed` 引入 Qwen2.5 转换，loader +23/−5，saver +6/−2；冻结的 `46db178e` 已包含它。当前目标的矩阵排列、前向和 bias 不需从头实现。旧 dlhetero 也确有 Qwen2.5 系列历史：`1c9eebb→eed1c6a` 是另一分支 `origin/wq/support_diff_impl` 加入 **72B** 几何的混合提交，同时改 Qwen3-32B 及 local/TE 路径。它是本次冻结 HEAD 的后继，没有找到同一 **7B** 目标首次接通并完成同等训练验收的历史父子对照。该 72B 总 diff 不能替代 7B 成本。
- **权重准备是实际部署工作。** 真实运行用厂商生产函数、实验 I/O 包装和完整再验证写出旧格式。另用真实 199 个键名及小标签检查冻结 `3dps/tools/megatron_merge_ckpt_ep.py`，TP1/PP1 能原样展平 199/199 项。旧 PP 合并工具的“7B”预设 32 层，28 层 PP4 的负控产生 21 个缺键、21 个多键及 126 个值错位。没有把小标签试验冒充完整厂商 CLI 跑通，也没有把 152 行实验包装全部算成必写的新模型实现。

## 复核入口

沐曦原始目录为 `/data/di-ps/overnight-20261202/qwen25-pair`。实际启动失败见 `legacy/attempts/stock-ps.log`、`modern/prepare-r1.log`。旧端目标差异见 `legacy/tools/{target-geometry,launcher}.patch`，新版镜像门槛见 `modern/vendor-profile.patch`；初始加载、实测拓扑及整模回装分别见 `shared/native-conversion.json`、`compare/recipe.json`、`compare/modern-full-install.json` 和旧组 `worker-ps-final-identity.json`。

偏置链、独立 PS 重放与全模型/分支历史核查分别见 `compare/aligned/bias-chain.json`、`compare/outer-overview.json`、`compare/aligned/published-bf16-v*.json` 和 `compare/family-history.json`。HF 六行参考数据在 `reference/STEP-CE-aligned.md`，FC1 原始权重、动量和重建值在 `reference/v1-anomaly-optimizer.json`。

解开证据包后，以下命令只在 CPU 上读取留存观测。预期主检查为 PASS，负控为非零退出。

```bash
sha256sum -c SHA256SUMS
python3 -B compare/replay_bundle.py
python3 -B compare/replay_bundle.py --negative
```

完整快照留在原机；全量权重对照与复跑方法保存在包内 `REPRODUCE.md`。

# Di-PS 首轮参数分歧追踪与适配成本对照

**定位结果。** 旧版在沐曦 `10.201.6.9` 的 Qwen3-8B、单 Worker、TP1/PP4/DP2、每步与 PS 交换的配方中，从 **DP0 尚未收齐的模型副本导出参数**。预取开启和关闭时，10 个预选坐标的 optimizer owner FP32、舍入后的 BF16、刚写回时两个 DP 副本各自的值均逐位相同。第一次跨组读到不同值的位置是 **PUSH 已确定、即将导出时**。4 个由 DP1 更新的异常点在原开启组的 DP0 侧仍是初值，随后在打包、真实上传帧和 PS 接收端都读到这个值。PS 按收到的候选正确计算，Worker 第二步也使用了各自 PS 发布的权重。

**干预结果。** 在冻结的 dlhetero 上改 2 个文件 **+5/−2**，保留 `--overlap-param-gather`，只在确认 PUSH 后、`client_send` 之前等待当前模型的 DDP 参数收集。原开启组严格上传检查 **6/10**，有 4 个预选点未取到 owner 的更新；关闭组与等待组均 **10/10**。三个条件均依次使用沐曦 C500 **0–7**，一个八卡 Worker、本机 Master 和 PS，各运行三步。逐元素比较两组实际发布的完整 FP32 权重，**等待组与关闭组在 v1、v2、v3 每轮均为 8,190,735,360 / 8,190,735,360 个元素逐位相同**。两种原始配方各自加观测后，也与各自先前的三轮快照逐位相同。 点击查看[逐环节数值表](STAGES.tsv)、[实际修复补丁](export-fence.patch)、[复跑命令](REGRESSION.md)和[原始观测与可执行回归包](trace-evidence.tar.gz)。

**配对目标。** 首选真实的 **Qwen2.5-7B-Instruct**。本机有全部 4 个分片，339 个 BF16 权重张量，含 28 层共 84 个 Q/K/V bias。新版首次注册家族的父提交 `999097f` 不认识 Qwen2，首次注册后仍漏这 84 个偏置，在 `75c22b4` 才与实物完全对齐。旧版须从实际 `dlhetero@1c9eebb` 镜像工作树及厂商 `Megatron-LM-3dps@46db178e` 起算，旧侧已有的转换与 PS 形状能力都应计入基线。详见[本机 checkpoint 清单及两端探针](CHECKPOINTS.md)。

## 首次分歧的逐环节实测

示例为 PP0 原生 `decoder.layers.0.mlp.linear_fc1.weight` 的扁平索引 **52,297,727**（从 0 计）。owner 为全局 rank 1、DP1，参数内所属区间为 [50,331,648, 100,663,296)，分片内偏移 1,966,079。下表将逐位相同的相邻读数放在一行，TSV 保留每一个独立观测值，包括两个微批及两个副本。

| 首轮 PP0 异常点 | 开启 overlap | 关闭 overlap | 开启 overlap，仅导出前等待 |
|---|---:|---:|---:|
| 初始权重 v0 | −0.0020599365234375 | −0.0020599365234375 | −0.0020599365234375 |
| optimizer owner FP32 | −0.002069928916171193 | −0.002069928916171193 | −0.002069928916171193 |
| owner 分片写入 BF16 | −0.0020751953125 | −0.0020751953125 | −0.0020751953125 |
| 刚写完本地分片的 DP0 | −0.0020599365234375 | −0.0020599365234375 | −0.0020599365234375 |
| 刚写完本地分片的 DP1 | −0.0020751953125 | −0.0020751953125 | −0.0020751953125 |
| 确认 PUSH 后、等待点之前的 DP0 | −0.0020599365234375 | **−0.0020751953125** | −0.0020599365234375 |
| 等待点之后的 DP0 | −0.0020599365234375 | −0.0020751953125 | **−0.0020751953125** |
| DP0 打包、已发 ZMQ 帧、PS 解码实收（三处各读一次） | −0.0020599365234375 | −0.0020751953125 | −0.0020751953125 |
| PS 实际伪梯度 | 0 | 0.0000152587890625 | 0.0000152587890625 |
| 实收值独立重放的 v1 / PS 实际发布 v1，FP32 | −0.0020599365234375 | −0.0020831299480050802 | −0.0020831299480050802 |
| 回装 / 第 2 步模块实际 BF16 参数（两 DP 各两个微批） | −0.0020599365234375 | −0.0020904541015625 | −0.0020904541015625 |

**正常对照。** 同一 FC1 的索引 3,145,727 由 DP0 持有。三组的 owner BF16 和真实上传值均为 0.00372314453125，PS v1 为 0.0037310791667550802，两副本第 2 步均读到 0.0037384033203125。此类 DP0 点上，开启预取时 DP1 的镜像也曾滞后，但执行上传的是 DP0，故上传值正确。另一对照索引 25,559,039 的 owner FP32 发生小幅改变，舍入为 BF16 后仍是 −0.023193359375，三组均正确保持该值。4 个 PP stage 各有一个仅关闭时改变、一个两边都更新的点，PP0/PP3 各另有一个 BF16 未变点。10 个点中 DP0、DP1 各自持有 5 个。4/10 是有意选点得到的数目，不能用于估计全模型异常占比；历史全量 v1 直接比较的计数是 741,881,641。

**外层计算。** 此次只有一个 Worker，实际组权和裁剪系数均为 1。记 PS 的 FP32 初值为 x、收到的 BF16 候选升为 FP32 后为 w，伪梯度 g=x−w。第一次 SGD/Nesterov 更新前没有动量历史，初始缓冲为 g，更新方向为 g+0.9g，学习率 0.8。回归按真实算子 FP32 舍入顺序逐项核对加权梯度、优化器梯度、动量与发布值。三个条件的 30/30 个首轮坐标都能由原始 PS 入站观测逐位复算。回装前再做 BF16 舍入，这解释了表中 v1 FP32 与 forward 数字的区别。

## 从已有证据到这次补测

| 环节 | 此前实际保存 | 本次新增直接观测 |
|---|---|---|
| optimizer 与副本 | 初始权重、整步 loss、grad norm | owner rank、分片范围、真实 FP32 master、该分片 BF16 缓冲、两个 DP 在原地 copy 后的值 |
| 导出与通信 | 发送版本和次数；曾从发布值反推候选 | PUSH 分支、等待前后副本、按层打包值、已提交给 ZMQ 的原始 PUT 帧坐标、PS 解码实收 |
| PS 更新与 v1 | FP32 快照、组权、裁剪系数 | 首轮实际伪梯度、动量、更新后 FP32；用实收值做独立重放 |
| 第 2 步 forward | 安装版本和 loss | 两个 DP 的回装值，以及每个 DP 两个微批实际执行的线性模块返回时的 `weight` 值与对象标识 |

采样基于两个旧快照预选而成，原生和规范坐标经过 30 次独立索引核对。forward 观测挂在已执行的列/行并行线性层及 TE 线性层上，位于 DDP pre-hook 之后，检查所持 Parameter 对象身份并读取同一坐标。冻结源码显示 MLP 把该 weight 传入矩阵乘，attention 的 TE 路径将模块权重交给 BF16 GEMM，本次 `fp8=None`。这里记录的是实际执行模块上的参数值，没有截取设备内核的每次访存。每组 10 个点、两个 DP、各两个微批，共 120 个第 2 步读数。

**源码与调用顺序。** 冻结的 `46db178e:megatron/core/optimizer/distrib_optimizer.py::_copy_main_params_to_model_params`（2159、2207 行附近）用真实分片区间回写本地 BF16 缓冲；`step_with_ready_grads`（2249 行）在关闭 overlap 时执行全量参数收集。该冻结版 `zero_grad` 实现本身只清梯度。开启 overlap 的前向路径见 `distributed_data_parallel.py::_make_forward_pre_hook` 与 `param_and_grad_buffer.py:269–287`。旧 dlhetero `integration/megatron_patch.py::wrapped_train_step` 在原生训练步后进入交换，`client/megatron_send_recv.py::try_interact_with_param_server` 先广播 PUSH，再由 DP0 导出。修复给这个边界显式传入 DDP chunks，只在 PUSH 分支调用 `chunk.start_param_sync(force_sync=True)`，等待在飞的 gather 或同步完成尚未派发的 gather。没有额外 PS 往返。补丁针对旧镜像实际含未提交改动的源码；纯修复和带观测修复的业务代码逐字核对相同。原仓均未修改。

**配方核对。** 三组同一镜像、输入、物理卡、TP1/PP4/DP2、每步同步。重新解析启动 stdout 的完整 **554 项** Megatron 实参，开启与等待组全同，关闭组唯一改变 `overlap_param_gather`；三组 `overlap_grad_reduce` 均开启。上次报告中的 545 项是旧解析器覆盖的子集。三步 loss 为原开启组 `12.42588 / 7.040615 / 3.102465`，关闭组、导出前等待组同为 `12.42588 / 3.628839 / 0.5810827`。三组均上传、回读三次，第三步确实使用 v2；各自最终 Worker 的全部 BF16 参数与自己的 v3 PS 转成 BF16 后逐位相同。在原开启组，从本组 PS 成功回装并不能补回首次上传时遗漏的更新。 本次全程只访问沐曦，三组在无外网容器中使用本机回环。三组 Worker 退出码均为 0，第三个快照完整写盘后驱动按预期终止旧 CPU 服务。已复核 C500 0–7 全部释放。

## 回归检查与权重候选

运行 `python3 -B owner-probe/regression.py` 可从 24 份 rank 观测及三份 PS 观测重算。严格模式要求“PS 实收 BF16 等于相应 optimizer owner BF16”；故障组仅在四个预选异常点违反该条件，关闭组和修复组均通过。另将一个入站值改一个 BF16 ULP，或删去该入站记录，两项负控均以退出码 1 拒绝。CPU 回放可在解开的附件内独立运行，命令见[回归说明](REGRESSION.md)。本机运行目录为 `/data/di-ps/overnight-20261202`。

本机 119 个可读候选目录中，61 个通过 safetensors 头、连续字节范围及索引检查，包含派生件和小夹具。Qwen2.5-7B-Instruct 的配置、分词器、4/4 分片的全文件哈希均与留存的实跑权重锁相符。旧 PS 的五项目标表没有 Qwen2.5，默认 Qwen3 几何拒绝该模型；给现有形状函数传入正确几何后，199/199 个旧原生张量形状可表示。厂商 Megatron 早在 `0d89fc4→d28e26ed` 就加入 Qwen2.5 转换，冻结的 `46db178e` 已包含它。实测用其生产转换器编码全部 339 个 HF 张量到 199 个原生张量，用新版 `bd4c787` 的生产绑定解码，又反向交叉验证，**7,615,616,512 个 BF16 元素双向逐位相同**。28 层均检出故意使用错误的 Q/K/V 偏置拼接或 gate/up 对调。旧侧需要另计的工作包括 PS 目标登记、Qwen3 启动配方改为 Qwen2.5 及端到端验证；现成的转换器和偏置算子属于两端比较开始前就可复用的能力。[逐值转换验证](QWEN25-LAYOUT.md)。 新侧实物头验证为 `999097f` 拒绝、`0113c4c` 与 `a0964cf` 仅声明 255/339 个权重、`75c22b4` 达到 339/339。历史新侧有 16 rank、两轮 PS 原始回执，各 rank 的四步 base 为 [0,0,1,1]。这些足以选择开展配对实验；两端从同一输入训练至使用 v2 的同功能新增成本仍待实作测量。GLM-4-9B-0414 可作更复杂的备选，其两处额外 norm 曾要求适配器、公共接口和 Megatron forward 同时改动。

**论文可写的结论。** 在本实验拓扑和训练配方下，旧 Worker 的步后 PS 导出早于非所有者副本的数据并行参数收集，导致部分已完成的本地更新未进入首轮上传。将同步移到参数交付边界，可以在保留 overlap 设置的同时逐位恢复关闭 overlap 的三轮完整 PS 轨迹。这项验证确定了旧实现的正确性条件，未测量首次接入新模型或硬件的人力成本。

## 上一轮对照记录

# Di-PS 沐曦单机适配成本对照

2026-12-02，北京时间。全部新实验在 `ailab@10.201.6.9` 的本地 XFS、CPU 和 GPU 上执行。

**已完成三次满规模单机实测。** 旧版原配方、新版、旧版单开关对照依次使用同一组沐曦 C500 **0–7（8×64 GiB）**，目标均为 **Qwen3-8B**。每次为一个八卡 Worker、一个本机 Master、一个本机 PS。三次都完成三次本地更新及三轮上传、回读，第 3 步实际使用 v2；GPU 已释放。两版模型与协调核心均改 **0 行**。旧版启动配置 **+8/−8**，额外对照再删一项；新版使用标准接口配置作业。

**论文可写的一句话：在同一组沐曦 C500 上，两版均可不改模型与 PS 核心完成已有 Qwen3-8B 的训练和换权，但旧版参数收集与上传的时序会显著影响更新；新版对 R1-Distill-Qwen-7B 复用既有 Qwen2 布局的直接成本证据，是一行改动解除真实配置的准入限制。** 本实验不能据此估计等数值正确性下首次接入新家族或新平台的总工作量。

**决定性对照。** 对比旧版两次运行实际解析的 545 项训练参数，唯一变化是关闭 `--overlap-param-gather`。首轮全量检查发现，有 **741,881,641** 个 PS 权重坐标仅在关闭时更新，反向情况为 **0**。关闭后，旧/新第二步 loss 的绝对差从 **3.407878** 降至 **0.003898**。三轮功能通过与训练轨迹数值一致是两个不同的结论。

| 本机观测 | 旧版 r1，预取开 | 新版 r3，预取关 | 旧版 r2，预取关 |
|---|---:|---:|---:|
| 第 1 步 loss，使用 v0 | 12.425880 | 12.414824 | 12.425880 |
| 第 2 步 loss，使用 v1 | 7.040615 | 3.632737 | 3.628839 |
| 第 3 步 loss，使用 v2 | 3.102465 | 0.579441 | 0.581083 |
| 首步与独立 HF FP32 CE 12.415565 的绝对差 | 0.010315 | 0.000741 | 0.010315 |
| 首步 grad norm | 105.986 | 105.960626 | 105.986 |
| PS 发布的版本 | 1、2、3 | 1、2、3 | 1、2、3 |
| Worker 退出码 | 0 | 0 | 0 |

[下载复核附件，包括源码补丁、运行配置差异、数值回执和三方对照](evidence.tar.gz)

## 一、两版是否完成了同一个任务

**初值与输入。** 采用沐曦本地 `/data/di-ps/models/Qwen3-8B-old-init/model.safetensors` 作为此次实验的规范初值。它是现存 8B 文件，不能从名称推定它与 9 月原始 PS checkpoint 等价。为旧版将每个 GQA 组的 Q/K/V 按 512/128/128 行拼接，合并 MLP 的 gate/up，生成 291 个旧张量。重新读取旧 `.pt`，按相反方向和 399 个规范张量逐元素核对，**8,190,735,360 个 BF16 值全部一致**。HF 文件 SHA256 为 `05aa2473f4684fa85e2f7356a75674b2ac95ab132bfdd2af4b0e7bd854b2c581`，旧格式为 `7ec3cf8026d409cd2d52ea074e57e4a8f90bd404ce2418bdbdf26ba19aaa33f8`。证据为 `shared/weight-identity.json` 和 `shared/prepare.py`。

输入取一段本地留存的 RedPajama token，周期为 64，构造一个旧索引文档及相同的新版 NPZ 窗口。各样本含 65 个 token、64 个移位标签，全 1 loss mask，无 pad。固定短窗口使旧 sampler 的洗牌不影响实际输入；loss 的下降不能解释为泛化或长程收敛。旧 PP 首尾阶段、两个 DP 副本实际读到的微批逐个与 NPZ 核对。NPZ SHA256 为 `cbdd8b4e643ff81f2741c39ef6f6b03e64c0a053a3d129e50cd78c2e0e171b8b`。证据为 `legacy-runs/r1/batch-rank-*.jsonl`、`audit.json` 及 `shared/metadata.json`。

**配方。** TP1/PP4/DP2，MBS1，累积 2，单 Worker 每步 4 例、256 个监督 token。BF16、平台 FlashAttention、分布式优化器，LR 恒定 1e-5，AdamW β=(0.9,0.95)、ε=1e-8、weight decay 0.01、裁剪 1。PS 使用 FP32 master 和 Nesterov（lr 0.8、momentum 0.9、裁剪阈值 1），唯一 Worker 贡献权重为 1。三次均开启梯度归约重叠。新版和旧版补充对照都关闭参数预取；两套 Megatron、交叉熵实现及参数传输仍有差异。本轮没有用训练耗时推算开发时间。

**版本与权重。**

- 旧端 8 个 rank 均从本机 PS 拉到初值。控制 rank 的六个微批实际版本为 `0,0,1,1,2,2`。PS 三次发布，Worker 三次发送、接收。第 3 步末，本地保存的四段 PP checkpoint 合并后，全部 8,190,735,360 个参数与末次 PS FP32 master 转 BF16 **逐位一致**。快照 `version.txt` 记输入版本，轮次采用 Master 发布记录和实际前向观测。见 `legacy-runs/r1/{audit,worker-ps-final-identity,sample-manifest}.json`。
- 新端 8 个 rank 的初值摘要分别与独立读取完整 HF 文件算出的各 PP 阶段摘要一致。每 rank 的实际序列为 `D0,U0,D1,U1,D2,U2,D3`，其中 U 的数字表示上传基于哪个版本。三步的 `baseVersion` 均为 0、1、2，v2 安装完成早于第 3 步开始。每轮 PS 接收 256 个监督 token、权重 1。最终同 PP 的两个 DP 副本摘要一致。见 `modern-tools/r3/verification.json`、`runs/worker1/training/rank-*.json` 和 `runs/ps0/result.json`。
- CPU 参考在同一主机、无设备、无网络的容器内运行。Transformers 4.51.0 官方 Qwen3 模型严格加载完整 safetensors，FP32 eager、eval、禁用 KV cache，全 64 个移位标签求平均 CE。逐 token 结果见 `reference/hf-first-step.json`。本轮报告连续误差，未事后设定数值等价阈值。

## 二、达到功能验收，各自改了什么

| 目标与口径 | 旧版 | 新版 | 证据能支持的范围 |
|---|---|---|---|
| 今晚运行已支持的完整 Qwen3-8B | 模型、PS、训练核心 0 行；镜像启动脚本 **+8/−8**，主要固定序列长度、单组权重、平坦 LR 和缓存路径；`get_batch` 旁路观测 **+21/−0**；独立调度脚本 74 行 | 从 `bd4c787` 冻结 531 个生产源码文件，逐字节与 Git 相同，**+0/−0**。单机容器封装 30 行，作业配置 50 行，只读 PS 采样 24 行。配置补丁和源码清单分别保存 | 两版均能复用已有模型。两套封装解决的问题不同，不能相加或相除得到开发成本。两版共同使用 88 行资产构造与校验脚本，其中旧格式需要逆转换 |
| 历史上旧 PS 首次识别 Qwen3-8B | `dlhetero 04d2862→251747b` 五文件 **+27/−12**；其中 `3dps/param_server/common/config.py` **+16/−4**，登记模型几何和 Q/K norm。用今晚真实 `.pt` 在 CPU 运行原生形状/加载检查，父版只有 **129/291** 个键同时满足名字、形状和层号，首个加载错误是 FFN 期望 (28672,4096)、实得 (24576,4096)。子版及实际旧 PS 均 **291/291** | 三机仓导入时已支持该 Dense 目标，没有严格配对的首次增量 | CPU 测试读取真实 checkpoint 元数据，数值和训练证据来自上节。删去一个 Q norm 键，旧原生检查仍能放行，故另做完整键集核对。见 `qwen3-parent/{results.json,parent-child.patch}` |
| 首选目标 R1-Distill-Qwen-7B | 本机旧 PS 的五项模型配表无 Qwen2。旧实现确有 QKV bias 条目，但套用 Qwen3-8B 档位期望 6,144 行，用 R1 的 4,608 行 BF16 偏置作探针即报形状错误。固定 36 层、Q/K norm 的 8B 启动参数也不适用 | 同一份真实 R1 配置在 `34cecdc` 因未知字段 `use_mrope:false` 被拒；在 `5417603` 通过，得到与留存清单相符的 **339 个张量、7,615,616,512 参数**。仅把 `src/di_ps/models/adapters/qwen2.py` 的 **+1 行**带入父版就通过，从子版撤回即失败。去掉字段两版均通过 | 证明这一行解除了字段准入限制。把字段改成 `true` 后新版本也放行，模型事实不变，因此不证明实现了 MRoPE。在本次检查的沐曦资产盘、模型目录、缓存和历史作业位置找到了配置、权重锁和回执，未找到这份蒸馏 checkpoint 的完整 payload；历史作业将全权重留在 PS。今晚未将它算作本机 R1 训练。见 `r1-ab/{origin,results,single-file-crosscheck,historical-binding}.json` |

**接口形成后的三笔增量可分别计数。** 三机仓 `999097f→0113c4c` 建立 Qwen2 家族，生产代码为 `src/di_ps/models/adapters/qwen2.py` +177/−0、`registry.py` +9/−3，另有夹具及测试。之后发现真实 Qwen2 checkpoint 带 Q/K/V bias；`a0964cf→75c22b4` 在同一适配器 +7/−3、测试 +7/−5，将三个偏置写入形状表并声明 `AttentionFacts.qkvBias=True`，没有改接口定义或协调核心。到 `34cecdc→5417603`，R1 才能沿这条路径复用偏置和布局；可归到该目标的生产改动只是准入名单 +1。整个提交另有 DeepSeek-V3 适配器 +2 和示例文档。按 `5417603:src/di_ps/models/adapters/registry.py::_bootstrap/model_adapter` 可追到 `qwen2.py::Qwen2Architecture.parameter_shapes`（第 73、145 行）及 `QWEN2` 注册项（第 193 行）。偏置和后端绑定已由前序开发承担，不能把 R1 的一行当成整套 Qwen2 支持成本。

在沐曦 CPU 运行两版原生 `tests/test_qwen2_adapter.py`，均为 **13 通过、0 跳过、0 失败**；测试与夹具哈希相同。测试包括偏置形状、配置拒绝和合成 HF 权重名字匹配，未覆盖留存配置的 `use_mrope`。两版测试均通过与真实配置一拒一收同时成立。测试日志、JUnit XML 和原始补丁在 `r1-ab/native-test/` 和 `comparison/history/`。

原 R1 配置的 SHA256 为 `8290d3c1e385e2616572eb6926f7e2745f901d1c13da95970326a8a73f6c379c`。如需补 R1 双版本训练，还需在沐曦本地提供与该权重锁相符的全部 safetensors、索引与 tokenizer，并为旧 PS 补 Qwen2 形状表、偏置与实际 Worker 权重绑定。历史多机报告有 16-rank/v2 回执，但其归档未固定 Di-PS 提交号。

## 三、为什么同一功能通过，仍不能写两版数值等价

每轮对 PS 的 FP32 master 按规范名字对齐，覆盖全部 399 个张量，每张量取至多 257 个等距坐标，合计 **93,255 个坐标**。这是连续三轮相同坐标的抽样，区别于旧版末步回装的全量比对。

| 发布版本 | 原配方旧/新不同坐标 | 最大绝对差 | RMSE | 差异 L2 / 旧版相对初值的更新 L2 |
|---|---:|---:|---:|---:|
| v1 | 7,376 | 4.639×10⁻⁵ | 5.409×10⁻⁶ | 1.136 |
| v2 | 9,013 | 1.348×10⁻⁴ | 1.363×10⁻⁵ | 1.070 |
| v3 | 10,125 | 1.857×10⁻⁴ | 1.992×10⁻⁵ | 1.037 |

首轮两侧组权和裁剪系数实际均为 1。旧/新首轮伪梯度范数分别为 0.322281 / 0.469334。由初始值及发布的 FP32 样本反推最近的 BF16 Worker 候选，7,353 个坐标不同。将各自反推候选分别送进各自 PS 数值更新，93,255 个观测值均逐位复现；给新旧 PS 同一候选，最大差仅 1.46×10⁻¹¹。因此，本轮的组权、裁剪和 PS 更新舍入无法解释观测到的分歧。候选是由输出反演得到，并非截获的完整上传。见 `comparison/{r3-rounds,candidate-replay}.json`。

### 只关闭旧版参数预取，分歧缩小了多少

在同一旧镜像、同一初始化文件、同一数据上新建隔离运行 `r2-no-param-gather`。启动器只删除 `--overlap-param-gather` 一行；从实际日志提取的 545 项训练参数除该布尔值外全部相同，`overlap_grad_reduce` 仍为 true。旧两次运行首步 loss 与 grad norm 相同。补充运行也逐批验证了输入、v2 后继续训练及末步全量回装，Worker 退出码 0。证据为 `legacy-no-param-gather-tools/single-factor.patch` 与 `legacy-runs/r2-no-param-gather/{observed-argument-diff,audit,worker-ps-final-identity}.json`。

**旧版开/关之间做了全量比较。** 对首轮结束后的全部 8,190,735,360 个 FP32 PS 坐标，6,757,034,309 个两次均未改变；691,819,410 个两次均改变且新值完全相同；741,881,641 个只在关闭时改变。只在开启时改变、或两次均改变但新值不同的坐标各为 0。以关闭预取时所有发生更新的坐标为分母，其中 **51.75%** 在开启时仍是初值。此处比较的是首轮两个**旧版** PS 的全量值。见 `legacy-runs/r2-no-param-gather/full-v1-ablation.json`。

**旧版与新版之间采用相同坐标的跨版抽样。** 下表误差为本轮更新向量之差的 L2 范数除以本轮对应旧版更新量的 L2 范数；各轮都从各自上一轮发布值起算。

| 配方与指标 | v0→v1 | v1→v2 | v2→v3 |
|---|---:|---:|---:|
| 旧预取开 vs 新版，逐轮相对误差 | 1.1364 | 1.0564 | 1.0397 |
| 旧预取关 vs 新版，逐轮相对误差 | 0.2815 | 0.2489 | 0.2455 |
| 旧预取开 vs 新版，更新方向余弦 | 0.6454 | 0.6349 | 0.6090 |
| 旧预取关 vs 新版，更新方向余弦 | 0.9604 | 0.9690 | 0.9698 |

首轮开/关情况下，两端不同的采样坐标分别为 7,376 和 676；第三步 loss 的绝对差也从 2.523024 降至 0.001641。对齐预取策略解释了本配置中大部分可见分歧，但对齐后三轮的更新误差仍可测量。见 `comparison/ablation-three-way.json` 及 `ablation-r2_to_modern.json`。

**源码解释与实测边界。** 旧厂商 Megatron `46db178e:megatron/core/optimizer/distrib_optimizer.py:2249–2274` 的分片优化器在关闭预取时先完成参数收集；此次补测核实，冻结版 `zero_grad` 本身只清梯度，开启后通过 forward pre-hook 调度相应收集。旧 `dlhetero` 实际 `3dps/param_server/integration/megatron_patch.py:77,106` 在原生 `train_step` 返回后立即进入 PS 交互，`client/megatron_send_recv.py::get_send_state_dict_tpcp` 从 DP0 的模型状态整理上传。新版 `bd4c787:src/di_ps/backends/megatron/native_runtime.py` 的 `prepare_parameter_exchange`（第 151–153 行）在 optimizer 已 step 时显式调用 `start_param_sync(force_sync=True, force_dispatch=True)`，同文件第 114、118 行调用该方法。这与旧侧部分分片在上传时尚未收齐一致。开关造成的发布值差异已由全量实验直接观察；每个坐标具体归属哪个 DP bucket 尚未用上传前逐 rank 快照逐项证明。最有区分力的下一项验证是在旧版保持预取开启，仅在上传前等待参数 all-gather，并核对各 rank 的分片摘要。

## 四、本机边界、源码与恢复

重构仓位于 `/home/ailab/fzg/git/Di-PS-Distribute-3nodes`，分支 `feat/megatron-bridge-integration@bd4c787c18240215ad84a7c34615bc1ec734442f`；原工作树有 25 个 tracked 文件改动，新版训练只用该提交快照。相邻前驱仓 `/home/ailab/fzg/git/Di-PS-Distribute` 为 `main@61131d6`，状态中仅有未跟踪文件，包括 P2P/metadata 脚本备份。三机仓现有改动涉及 `megatron/hot_path.py`、`platform_runtime.py` 和 `plugin_contract.py` 等；两份状态清单见 `comparison/history/*status.txt`。旧沐曦 Worker 镜像 `eeaa671f…` 内的 `Megatron-LM-3dps` 为 `mx/master-0.12.0@46db178e`，`dlhetero` 为 `master@1c9eebb`；两侧 dlhetero 的 `3dps/param_server/common/config.py`、`integration/megatron_patch.py`、`master/manager.py` 和 `ps/server.py` 等有未提交改动；厂商 Megatron 的 `pretrain_gpt.py`、`megatron/training/training.py` 等也有。实际源码、入口、状态及补丁均已冻结。旧 PS 镜像 `47ba4f7a…` 的 Master/PS 原码在本机可用，先用一个小张量在无外网容器实证 readiness，再加载全量权重。原 `daimeng-3dps-mx` 容器和 9 月日志仍可定位，正式运行使用本机同源镜像新建容器。

**旧版真实启动链。** 镜像 `Megatron-LM-3dps/train_qwen3_8B_3dps.sh:1,107,287` 注入 dlhetero 的 Python 路径，传 `--use_ps`，用 torchrun 启动 `pretrain_gpt.py:44–50,335`。该入口应用 dlhetero 补丁再进 `pretrain`；`3dps/param_server/integration/megatron_patch.py:59,66,106` 接管首次加载和步后交换，`client/megatron_send_recv.py:197,296` 收发；本机 CPU 角色分别进 `3dps/launch_master.py::main` 与 `3dps/launch_ps.py::main`。9 月 7 日原容器的留存元数据有外机 PS 地址、挂载到 `/app/public` 的共享盘及本机镜像 ID。后来另一次运行的 `/data/di-ps/legacy-3dps-r8/start_worker.sh:9–10` 也把 `PS_SERVERS` 指向外机、把权重和输入放在该共享盘，只有 torchrun 的 `MASTER_ADDR` 指向回环。今晚将服务和资产都移至本机。9 月能绑定沐曦容器、镜像、端点及日志；因镜像有未提交补丁，容器工作层脚本后来也改过，不能从留存材料给原文档绑定唯一干净 Git 版本。

旧版 Master/PS 置于 `network=none`，Worker 加入其仅含 loopback 的网络命名空间。新版三个角色在同一个 `network=none` 容器中本地启动。地址、torch rendezvous、NCCL/Gloo 路由均指向本机。无远端角色、无 NFS 挂载、无容器端口对外发布。新版 r2 在首步前因外部只读 Megatron 目录对 UID 1001 不可读而退出；r3 改用镜像内已验源的 `d580efc`，未改训练代码。成功镜像为 `912c1213…`，八 rank 均报告实际使用 MetaX BF16 Flash、无 fallback。MACA Torch、Flash 算子和运行时兼容处理属于软件栈成本。

硬件部分另查了沐曦本机留存的 `backend-metax-gap-control-8s4-20261105-r3` 和 `backend-metax-gap-p2p-8s4-20261105-r1`。两份源码包哈希 `3a47e8cb…`、529 项源码清单、镜像及输入一致；配置逐字段只差 `MCCL_P2P_DISABLE` 从 1 改为 0。历史两组均完成 8 步、两轮同步，逐 rank 逐步 loss 最大绝对差 0.000216。它支持“此平台策略可只改一个启动字段”，不能估算首次移植成本。归档位于三机仓 `artifacts/verification/bf16-native-ablation/`。当时含异构角色，今晚没有重跑该作业。

**硬件代码归因。** 前驱仓 `8bfda71→241b0af` 同时引入多平台部署和 Megatron 支持，`src/di_ps/training/torch_cuda_resources.py:41` 调用 `torch.cuda.set_device`。该提交覆盖昇腾、沐曦和共用后端，整笔行数无法作为沐曦增量。三机仓 `bd4c787:src/di_ps/platform/builtin_hardware.py::providers/_initialize` 注册设备并检查 vendor MACA Torch（第 51–53 行），通过 CUDA 兼容 API 初始化；`_flash` 选择 `flash_ops.py::CudaCompatibleFlash`，后者导入镜像里的 `flash_attn_func`。责任分布在 Di-PS、Megatron 及厂商镜像。可单独归因的后续提交是 `affaccd→cbfe31e`：`example/legacy-backend-bridge/run.py` +59/−4（整份入口），其中第 164、169 行分别注入 MCCL P2P 和 MACA 小页变量，生产 `src/` 改动 0 行。当前默认值见 `bd4c787:src/di_ps/platform/execution_profiles.py::profile_environment`。上文留存作业隔离的是 P2P 一个变量。要比较首次移植成本，最值得补的是固定同一 Qwen3 配方和同一 Megatron 基线，在已有与新增平台各保存 Di-PS、启动器和厂商依赖的独立补丁及同一 PS 数值验收。

完整证据保存在沐曦 `/data/di-ps/overnight-20261202/`。以下命令均在沐曦执行。训练命令前的检查均可在 CPU 上复核；实际重跑需有空闲 0–7 卡，使用新运行编号。

```bash
cd /data/di-ps/overnight-20261202
python3 legacy-tools/verify.py legacy-runs/r1
python3 modern-tools/verify.py modern-tools/r3
python3 comparison/compare_rounds.py modern-tools/r3 --output /tmp/dips-rounds-recheck.json

python3 comparison/ablation-three-way.py --modern /data/di-ps/overnight-20261202/modern-tools/r3

# 复现训练，各次依次运行
bash legacy-tools/run.sh rerun-a
(cd modern-tools && ./container.sh prepare r5 && ./container.sh run r5)
bash legacy-no-param-gather-tools/run.sh rerun-b
```

旧版基线和补丁见 `legacy-tools/{COST-MANIFEST.md,launcher.patch,SHA256SUMS}`。新版见 `modern-tools/{experiment.patch,config-overrides.json,experiment-cost.json,source-sha256.json}`。两次实验之间的日历时间、观测脚本行数均未用来估计人日。

