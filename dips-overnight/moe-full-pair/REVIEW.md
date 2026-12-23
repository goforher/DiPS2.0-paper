# 完整 Qwen3 MoE 配对的独立审查

2026-12-10。本次只读核对本地源码快照和证据；未访问训练机器、未运行模型、未改正文。下列状态是本次审查时的状态，不替代之后生成的运行回执。

**现有组件验证成立，但尚不能推出“完整模型接入工作量从 127 行降为 15 行”。** 更关键的是，旧 `251747b` 与新 `215c5c6` 均已有 sequential MoE 路径；完整 checkpoint 的部署没有必须启用 grouped-expert 的功能要求。先尝试双方已有路径才是公平的配对，结果可能是旧版也无需修改专家交换核心。

## 已有证据能证明什么

| 证据 | 可支持的结论 | 不能支持的结论 |
|---|---|---|
| `../moe-pair-proof/PROOF-STATUS.json` 和两组 CPU 四进程回执 | 在合成、缩小宽度的专家状态上，两版指定组件补丁完成三轮专家导出、外层更新核算和回装；后续 FFN 使用 v2；PP/EP/EDP 与负对照得到检查 | 完整 Qwen checkpoint 加载、attention/router/LM 训练、C500 算子、生产 Worker/PS 通信已经通过 |
| `legacy-route.json`、`modern-inspection.json`、保存的父提交源码 | 双方已有 sequential 支持；旧接口仍需要配置其目标形状；新接口已有 canonical HF 布局 | 原父版本运行成功；候选修改全部必要；目标部署或首次家族接入成本已降低 |
| `tools/legacy_convert.py` 与独立 `tools/verify_converter.py` | 转换和逆校验方案覆盖全模型，包含独立 head_dim、GQA、Q/K norm、router、6144 个专家 | 完整转换已执行并与官方所有权重逐值相等 |
| `modern-sequential-common-sgd0.patch` | 在 `215c5c6` 上可用 +4/−7 行草案改为 SGD0，并拒绝未验证的优化器 checkpoint 恢复 | SGD/C500 三步已经通过；这 11 行属于模型适配成本；正式 Adam 配方无需额外工作 |

## 最值得先解决的可比性风险

1. **FP32 是实际配方前提，不能隐去产生的代码改动。** 旧 `251747b:3dps/param_server/integration/megatron_patch.py` 在初次加载和每次交换中均写死 `model[i].module.module`。厂商 `46db178e:training.py:1027` 仅在 fp16/bf16 时增加 Float16Module，FP32 只套 DDP；需保留原父实际失败，再将必要 unwrap 修复单列为精度/训练器前提。该结论目前是源码风险，不是已发生的失败。旧父包还在 import 时自动 `apply_patches()`，与 live pretrain 的显式调用可能重复；不得把修改 bootstrap 的工作藏进观测脚本。

2. **相同 router 系数的字符串不等于相同目标函数；本次已能保留非零 auxiliary loss。** 新 `215c5c6:src/di_ps/models/megatron_qwen.py:57` 将 coefficient 除以 DP，训练器 `tp_run_worker.py:244` 对 DP 梯度求和；旧训练器梯度按 DP 取均值。独立比较实际 vendor 与新镜像源码后，四个 aux 相关函数逐字相同；TP1/CP1/allgather 时 aux token 范围都是本地 microbatch，PP 都设 scale=1/M。旧系数 `c` 与新系数 `c/D` 均得到 `c/(D*M) × Σg`。证据和复算见 `AUX-SCALING-REVIEW.json`、`tools/review_aux_scaling.py`，这是源码与代数验证，仍需记录实际运行配置与第一步数值。主损失旧版逐 microbatch 取平均，新版按全局监督 token 数归一；因此应使用每个 microbatch 监督数相同的输入（例如全部为 1 的 mask），并对账实际 token/label/mask 与 DP 样本顺序。无需为了字面系数不同而关闭 aux。

3. **成功启动和 finite loss 都不能证明加载完整。** 旧 `251747b:common/initialize.py:check_state_dict` 只遍历传入键；新 `215c5c6:qwen_layout.py:native_bindings` 的 direct 部分只加入实际存在的 native key。双方都应独立比较“应属于该 rank 的 canonical 键/切片集合”与实际绑定集合，并证明绑定共享真正训练参数的 storage。三轮导出/回装必须覆盖相同集合，尤其 48 层 router、96 个 Q/K norm、6144 个专家。

4. **`baseVersion=2` 只是控制状态。** 应在第三步第一个 forward 前记录实际参数分片，与独立核验的 PS v2 对账，涵盖全部绑定；同时确认 v2 确有数值更新。不能让日志 version 自增或只取某一 norm 的样本冒充全模型安装。允许用全值摘要连接已做逐值检查的相邻边界，但需固定 dtype、顺序、shape 和 key，避免只比较部分参数。

5. **部署增量和首次家族支持是不同实验。** 本次两边父提交已支持 sequential MoE。即使 full run 通过，它能回答的是在所列已有能力与厂商栈上部署这个 checkpoint 的实际增量。首次建立 Qwen3 MoE 家族支持仍需另找适当前驱及其补丁；不得用当前配对或整仓重构 diff 代替。

## 必需的有限收尾

- 固定官方 revision 与所有分片 hash，实际运行完整转换和独立逆校验；预期 18,867 个 HF 参数键、12,627 个 legacy sequential 原生参数张量、30,532,122,624 个标量。转换正确只解决文件布局，不替代 native binding 核查。
- 在相同八卡、输入及可比 FP32/SGD0 配方下，先保留双方原路径的首次结果，再逐项应用由实际阻塞要求的最小修改。不要强制 grouped backend 来制造更大的旧版修改量。
- 用生产角色启动路径完成两边各三步、三轮上传/聚合/回读，核算外层规则并核对第三步参数来自 v2。单 Worker 是合法拓扑，报告不得暗示验证了双 Worker 聚合或长期收敛。
- 发布一个可复算账本：基线、实际使用树/镜像 hash、修改理由、父补丁、新增/删除行、运行回执。目标适配、配置/部署、共用训练前提、厂商依赖改动、观测脚本分别列出，**同时给出全部必要改动总量**。

转换器当前还包含可选 grouped 分支及详尽 manifest 记录。不能简单把整个 198 行文件称作 sequential 部署的最小成本；应保存实际通过版本，并将必要转换、额外观测与未用可选分支分开报告。对新版也采用同一口径，已有 HF loader 作为明确复用依赖列出，而不是暗示加载工作消失了。

本审查不要求重新扩大 H、模型规模、带宽或硬件范围。当前最窄且可靠的表述是：**解耦后的布局接口在受控专家交换验证中减少了为该布局新增的协调代码；完整 checkpoint 的部署成本差异仍待配对验收，且不预设差异必然很大。**
