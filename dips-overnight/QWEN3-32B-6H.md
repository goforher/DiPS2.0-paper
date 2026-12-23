# Qwen3-32B 六小时训练：已提交后台流程

更新（2026-12-08 01:36，北京时间）：权重已全部下载并通过SHA256校验；01:33启动八卡短测，状态为 `SMOKE_RUNNING`。八rank已建立沐曦FlashAttention模型，各卡已有约24 GiB进程显存；尚未确认首步loss和PS轮次通过。总预算硬截止07:33。下文等待下载的数据为提交时历史快照。

2026-12-08，当前阶段 **WAITING_FOR_VERIFIED_DOWNLOAD**；尚未启动 GPU 训练，六小时 GPU 预算尚未开始。此文件是提交时快照，实时状态以沐曦 `RUN-STATUS.json` 为准。

## 当前已完成

- SSH 短暂断连后已恢复。重新检查 C500 0–7，无设备进程；每卡基础占用约 858 MiB。主存约 1.9 TiB 可用，数据盘约 15 TiB 可用。上卡前监督程序还会重新检查，发现占用即停止，不接管其他任务。
- 固定官方 `Qwen/Qwen3-32B@9216db5781bf21249d130ec9da846c4624c16137`，总下载量 65,535,847,983 字节，约 61.04 GiB；包含 17 个 BF16 权重分片。下载来源 ModelScope／HF-Mirror，仅使用与现有官方版本锁的 SHA256、文件长度一致的内容。
- 先探测两镜像，再从 32 路单源调整为 64 路跨分片双源并发，保留已完成分段。提交状态采样约 26.17 GiB 已落盘（包含未完成分段），本次双源已完成分段平均约 21.8 MB/s。这不是保证持续速度，也不是证明所有下载方法中的全局最优。
- 真实 WikiText-2：训练 19,697 条 129-token packed rows，即 2,521,216 个监督 token；固定 seed 42。独立 validation 经标准化文本精确排除训练重复后，取 64 条，8,192 个监督 token。原始文件、分词器、数据文件哈希已记录。
- 全部角色限定本机：一个八卡 Worker、本机 CPU Master、一个 CPU PS；容器 `--network none`，控制和数据地址均为 loopback。配置 dry-run 通过，GPU 尚未挂载用于训练。
- 已部署后台监督程序。CPU 上的观察器加载检查通过；新增 PS 模型快照的保存／回读逐值及 SHA256 回归通过。

## 自动执行顺序与边界

1. 等完整下载、全部文件大小和 SHA256 校验完成，生成 `DOWNLOAD-READY.json`；下载准备等待最多两小时。
2. 重新检查八卡空闲。启动三步短测，每步同步，共发布并回读 v1、v2、v3。
3. 验收八 rank 全部完成、loss 有限、第三步使用 v2、三轮 PS 发布齐全。任一失败则记录阻塞并停止，不进入长训。完整新目标优化器数值 oracle 尚未实施，不把传输校验冒充该 oracle。
4. 短测通过后，以同一初始 checkpoint、同一数据和干净 PS 状态开始新版长训，H=16。根据短测耗时估计有界步数；六小时硬截止独立于估计值。
5. **首次 GPU 短测启动起最多 21,600 秒**，包含短测、两次运行间隔、长训和清理。独立截止进程只处理带本次实验标签的容器，提前请求停止，截止时强制清理仍存活的本次容器。

当前没有 `BUDGET.json` 的已开始计时记录时，不能报训练开始时间或预计精确完成时刻。长训自然完成可能早于六小时，截止也可能中断尚未结束的周期；按实际完成周期报告。

## 固定配方

| 项目 | 本轮设置 |
|---|---|
| 目标 | Qwen3-32B 官方 BF16 权重，因果语言建模继续训练 |
| 设备／拓扑 | C500 0–7；1 Worker；TP8 / PP1 / DP1；Master、PS 均在本机 |
| 数据分配 | 单 Worker 使用全体训练数据；本轮不能得出多 Worker 均分、异构贡献或多节点带宽结论 |
| 序长／批量 | 序长128，micro batch1，梯度累积1；每步128监督 token |
| 本地优化器 | 仓库已有 `DI_PS_MATCHED_DEVICE_ADAM=1` 分块 AdamW；BF16梯度、FP32主权重及动量；LR1e-5、clip1.0 |
| 外层 PS | Nesterov，lr0.8、momentum0.9、clipPseudoGrad1.0；normThreads12 |
| 执行 | 厂商 FlashAttention；逐层重计算1；TF32关闭；通信重叠关闭 |
| 验证 | 初始完整64条；短测每轮2条；长训每轮16条、每256步完整64条。小样本和完整验证分别比较 |
| 源码 | 既有冻结 `layout-decision/source-bd4c787`，529个Python文件已保存摘要；只读挂载，不使用当前脏工作区 |
| 镜像 | `sha256:912c1213ff84d82807907cf82690e6eef9ffdee1e2303c15bfeb3b6081d3f53d` |

原生 Megatron 分布式优化器的 FP32 梯度使 32B 的基础状态预算超过本批八卡容量；本轮先尝试已有分块 Adam 路径，实际是否容纳须由三步短测确定。此差异明确列入配方，不归因为重构加速。本轮是新版单机长训基线，不是已完成的新旧版性能配对。

## 记录和产物

- `resources.jsonl`：约每15秒设备状态、主存、容器资源及最新训练进度。
- `jobs/*/runs/worker1/`：逐步 loss、监督 token、梯度范数、local step/baseVersion、验证 loss、TensorBoard及最终 rank 回执（正常完成时）。
- `jobs/*/ps-events.jsonl`：上传／回读、接受、聚合、PS本地发布及模型保存边界。PS本地发布不等于已完成Master确认或Worker安装；结合回执判断。
- `jobs/*/model-snapshots/v*/`：第1版、每16版、自然终版及截止前请求的模型保存点；FP32 PS canonical flat array、描述和哈希。模型保存同步阻塞时间纳入端到端窗口，另列 `model_snapshot_begin/end`；不能隐藏其代价。
- **模型快照不含 Worker Adam、RNG及完整恢复协议状态，不能声称可直接续训。** 若硬截止打断保存，只有完整 manifest 和校验通过的文件才有效。
- `SMOKE-PASS.json`、`LONG-PLAN.json`、`BUDGET.json`：分别在相应阶段成功后生成；不存在不能视作已通过。
- 保持原计算 profile、H=16/128历史结论、旧版审计及PS合成诊断边界不变。

## 路径与查看命令

远端实验根：`/data/di-ps/overnight-20261202/qwen3-32b-performance-20261208`。监督进程提交确认 PID 为3770952，后续重载后的实时PID应通过命令检查，不仅依赖此提交编号。

```bash
ssh ailab@10.201.6.9 'cat /data/di-ps/overnight-20261202/qwen3-32b-performance-20261208/RUN-STATUS.json'
ssh ailab@10.201.6.9 'tail -10 /data/di-ps/overnight-20261202/qwen3-32b-performance-20261208/download.log'
ssh ailab@10.201.6.9 'tail -30 /data/di-ps/overnight-20261202/qwen3-32b-performance-20261208/supervisor.log'
```

若报告 `BLOCKED_OR_FAILED`，先读对应 `smoke-prepare.log`、`smoke-launcher.log` 或 `jobs/smoke/launch-logs/worker1.log`；不要重用已启动的运行目录或绕过短测门槛。下载器支持复用完整分段，但重启前必须确认旧下载进程已经退出，避免两个进程写同一分段。

本地提交证据：[QWEN3-32B-START-STATUS.json](QWEN3-32B-START-STATUS.json)。这份文件记录提交时状态和脚本摘要，不是未来训练完成证明。
