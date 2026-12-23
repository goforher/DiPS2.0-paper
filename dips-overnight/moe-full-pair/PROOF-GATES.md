# Qwen3-30B-A3B-Base：完整配对的证据门槛

2026-12-11 更新：完整权重下载、旧格式转换及独立全量逆校验已通过（18,867 个 HF 张量、30,532,122,624 个参数逐值一致）；尚未完成两版三步训练。原始证据在 `resume-20261211/REMOTE.json`，以下准备期清单保留历史语境。此前的 grouped-expert 回归可证明所测部件正确，不能证明完整模型接入成本降低。论文正文保持不变。

## 已有证据与缺项

| 要证明什么 | 已有证据 | 仍缺少什么 |
|---|---|---|
| 同一真实 checkpoint | 已锁定 `Qwen/Qwen3-30B-A3B-Base` revision `1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9`；HF 与国内下载源的 16 个 shard 长度和 LFS SHA256 一致；约 61.08 GB 正在下载 | 完整文件落盘校验；旧格式转换及对全部 18,867 个 HF tensor 的独立逐值逆校验；两端运行时实际绑定的分片完整覆盖 |
| 完整训练正确 | 此前缩小 hidden/FFN 的合成 FFN 前后向及 SGD 回归通过；本次已核对 full MoE 的模型几何和源码路径 | 同一 C500 卡组上完整 attention、router、expert、LM loss 的三步运行；相同 token、loss mask 和可比配方；每步真实更新与有限 loss |
| 生产 PS 闭环正确 | 此前实际 Gloo 导出/回装和独立调用的 PS 数值内核回归通过 | 真实 Worker/Master/PS 的三轮上传、接收、聚合、发布及回读；第 3 步 forward 前实际参数等于 v2，不能仅凭日志版本号 |
| 全部必要适配修改减少 | grouped 边界隔离补丁旧 127、新 15 行增删已核查；新版其中 2 行属于共享 Worker 分组规则 | 完整运行从原父版到验收通过的全部必要修改，包括转换、模型、Worker、外部厂商依赖与启动配置；分开列通用前提与测试观测代码 |

## 对比较路径的一项纠正

旧 `dlhetero 251747b` 和新 `Di-PS-Distribute 215c5c6` 都已支持 sequential experts。部署完整目标不必选择 grouped-GEMM，所以 **127→15 不能当作该 checkpoint 的总适配成本，不能据此宣称约 8.5 倍减少**。主配对先走原 sequential 路径；若旧版零改模型/PS 核心即可通过，必须保留并报告。

即使本次完整配对通过，这两个父版都已有 MoE 家族基础，因此首先支持的是“已支持家族上部署这个 checkpoint 的增量”。“首次建立家族支持的成本”需要另选家族引入前的基线，不能从本次部署配对外推。

## 冻结的起点与候选配方

- 旧源码：`251747b9bd3b2ac34c9cb8626dafac5815265cf4`；厂商 Megatron：`46db178e57ce5d48581c70ec197b1686ec234516`。
- 新源码：`215c5c6f14968a7f2a6a35a97b77d4bc3e72ccea`。
- 三者均在沐曦新目录中使用 clean `git archive` 归档，原工作树不变；现场 dirty diff 另存，不悄然混入基线。
- 候选拓扑 `TP1/PP4/DP2/EP2`、同一八卡顺序、一次只运行一版；实际卡组尚未取得空闲分配，不提前写成实测。
- 候选参数/计算/交换均 FP32，SGD momentum=0、weight decay=0、关闭本地 gradient clip、TF32 关闭；原 BF16 checkpoint 升 FP32 不损失初值。这样可避开八卡 Adam 状态的容量限制，但实际峰值仍须测量。
- 新历史训练器硬编码 AdamW，待测 SGD0 通用前提补丁为 `+4/-7`，模型与 PS 核心零修改目前只是候选路线。旧 FP32 解包及 local GQA 的潜在问题必须先记录实际失败，修复单列为通用运行前提。
- 新历史 PS 无动量、无裁剪、outer LR=1；旧侧须显式对齐，不能拿两个不同外层更新规则比较。单 Worker 的期望值也按实际 FP32 算术复算，而非假定上传值与发布值逐位相同。

当前配置、输入与观测入口仍在核对，以上不构成已冻结的 GPU 运行计划。正式启动前还须保存输入哈希、全部地址与最终配方。

## CPU 准备与资源阻塞

沐曦任务目录：`/data/di-ps/overnight-20261202/moe-full-pair-20261210`。下载使用 ModelScope 国内源，HF mirror 作为回退，固定文件版本并校验；模型不经过 Mac。

CPU 准备入口是 `tools/cpu_stage.py`。已提交一次等待下载完成的进程，随后依次在无网络、无 GPU device、8 CPU、384 GiB 内存上限容器内进行转换与独立验证。它不会启动任何训练角色。状态见远端 `CPU-STAGE-STATUS.json`，最终结果见 `CPU-STAGE-RESULT.json`；未生成 PASS 之前不能写作校验通过。转换产物约 122 GB，独立验证将覆盖 30,532,122,624 个参数。

本机另一项获授权的 Qwen3-32B 三平台作业已分配 C500 0–7，计划截止为北京时间 16:33:16。瞬时 `mx-smi` 无进程不代表资源分配已释放，本任务未启动 GPU。后续需重新核对分配和实际空闲；本目录不会自动抢占或停止另一作业。

只读恢复检查：

```bash
ssh ailab@10.201.6.9 'python3 -c '\''import pathlib; r=pathlib.Path("/data/di-ps/overnight-20261202/moe-full-pair-20261210"); [print(n, (r/n).read_text()) for n in ("DOWNLOAD-STATUS.json", "CPU-STAGE-STATUS.json") if (r/n).exists()]'\'''
```

请勿重复启动已提交的下载或 CPU 准备进程。失败时先看原日志，再用新的输出编号修复；不覆盖失败证据。

## 可复核文件

- [旧侧源码和运行路径](legacy-route.json)、[新侧源码和运行路径](modern-inspection.json)。
- [新侧通用 SGD 前提](modern-sequential-common-sgd0.patch)、[仅生成配置的入口](prepare_modern_sequential.py)。
- [旧格式转换器](tools/legacy_convert.py)、[独立逆校验器](tools/verify_converter.py)、[CPU 准备启动器](tools/cpu_stage.py)。转换器包含可选 grouped 分支和清单记录，整文件行数不得直接称为最小必要 sequential 部署代码。
- [前轮组件结果与边界](../moe-pair-proof/PROOF-STATUS.json)。
