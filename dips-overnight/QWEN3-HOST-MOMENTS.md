# Qwen3-32B：主存暂存动量、GPU 执行 Adam 更新

状态：小规模数值回归和真实八卡三步、三轮 PS 验收均通过；自动长训运行 997.50 秒后退出，原因尚未读取。详细 SSH 诊断连续两次因自动审批超时未执行。尚无稳定长训结论。

## 资源与固定条件

仅沐曦 `10.201.6.9` 的 C500 0–7，TP8/PP1/DP1，一个 Worker 和本机 PS。Master、PS、Worker 在同一个禁外网容器中通过 loopback 通信。保持原 Qwen3-32B checkpoint、WikiText 输入、seed=42、序列长128、micro-batch=1、accumulation=1、BF16 计算/传输、FP32 主权重和 Adam 动量。H=1 三步验收通过后允许 H=16 长训。PS 仍在 CPU 执行；本方案的“GPU 计算”指 Worker 的模型、梯度和 Adam 张量计算。

原六小时总预算截止：2026-12-08 07:33（北京时间），包含第一次失败、修改、回归、重试和收尾。没有重置预算。

## 唯一源码修改

远端根目录：`/data/di-ps/overnight-20261202/qwen3-32b-performance-20261208`。

原冻结源码：`/data/di-ps/overnight-20261202/layout-decision/source-bd4c787`。

隔离副本：`source-host-moments`。仅修改 `src/di_ps/training/device_sharded_adam.py`：按现有参数顺序选择整参数动量，直到每 rank 至少达到 8 GiB；因整参数粒度，实际值可能稍超过目标。两个 FP32 动量存于普通 pageable 主存，其余参数状态留在 GPU。每 4,194,304 元素分块将两组动量传入 GPU，调用原来的 FP32 functional AdamW，再把更新后的动量同步写回主存。所有梯度先按原路径完成汇总和裁剪，再执行更新。标量步数记账沿用原实现。

为了计时和最先验证正确性，各搬运及 offloaded Adam 块前后显式同步；当前版本没有通信计算重叠或 pinned-host 优化。不能把这个同步实现当作最快可达卸载性能。完整优化器恢复仍未验收，PS 保存的是模型快照。

## 数值证据

`qwen32-host-evidence/HOST-MOMENTS-REGRESSION-PASS.json`：在 C500 上比较未改原实现和主存动量实现，连续三步，每步两次梯度累积，含非整块尾部、裁剪、混合主存/显存动量以及模拟 PS 安装。三个步骤的模型参数、FP32 主权重和两组动量均逐位一致。207 次 Adam 分块调用均检查参数、梯度、两组动量为 CUDA FP32。该小规模回归不是实际 32B 的全状态 oracle。

真实模型验收目录 `jobs/smoke-host` 与原失败目录 `jobs/smoke` 分离。要求三步完成、PS 发布/回读 v1/v2/v3、第三步基于 v2、loss/validation 有限。将另外对照原始首步 loss、gradNorm 和 v1 模型快照 SHA256，不能用首步通过代替第二步容量验收。

## 复跑与证据

首次小回归：`bash tools/qwen32-container-host.sh regression regression-host`。

验收启动：`python3 -u tools/qwen32-supervise-host.py`；该命令沿用现有 BUDGET，拒绝重用已启动作业目录，不应直接重复执行当前运行。新实验需独立 tag/目录并保留预算。监管器仅在回归和三步验收通过后启动长训。

脚本本地副本：`qwen32-container-host.sh`、`qwen32-prepare-host.py`、`qwen32-regression-host.py`、`qwen32-supervise-host.py`。

远端每 rank、每本地步骤记录 `jobs/<tag>/optimizer-host-metrics/rank-*.jsonl`，包含 H2D、GPU Adam、D2H、optimizer wall、传输字节、主存动量字节及 PyTorch 显存峰值。搬运时延仅覆盖所卸载的部分；完整 optimizer wall 包含其余 GPU 状态更新和权重安装。最终以完整训练步及 PS 同步后的端到端耗时判断收益。

补丁与 SHA256 见 `qwen32-host-evidence/host-moments.patch` 和 `HOST-MOMENTS-SOURCE.json`。原 OOM 日志、原 v1 快照和冻结计算 profile 均保留。本次是容量修复实验，不是旧新版重构收益配对。

## 实际三步结果与长训边界

八 rank 完成 v1/v2/v3 回读、第三步基于 v2；loss = 2.7735407352 / 3.0089592934 / 2.7819011211。v1 全量模型快照 SHA256 与原失败作业相同：`515e8a8044d0673f6cbcd9b1c9e070ea74c5ddb47718b9f639d06c31b1c205c5`。首步 loss 和 gradNorm 也完全一致。

每 rank 8.03046 GiB 动量改存主存。全 rank 最大 PyTorch allocated 峰值 53.5651 GiB，reserved 峰值 58.7852 GiB。第 2/3 步各 rank 最大 optimizer wall 为 2.2502 / 2.1529 秒，首步为 6.3912 秒；第 3 步完整本地训练为 3.6280 秒。三步含 PS 和快照总计 1967.04 秒。当前主存方案消除了已观测的第二步 OOM，但长训退出原因尚未定位，因此不能推出长期稳定。

远端已生成 `HOST-MOMENTS-SCORE.json` 和 `SMOKE-HOST-PASS.json`；以上读取结果来自 2026-12-08 03:08:59 左右的成功 SSH。后续日志读取两次因自动审批超时未执行，尚未把这两个原始 JSON 接收至 Mac。当前本地证据不能冒充完整远端原始证据包。
