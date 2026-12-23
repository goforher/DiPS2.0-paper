# 沐曦旧训练栈的实际接线和可归因范围

**可以同条件比较的子需求是沐曦 BF16 因果 GQA 的 FlashAttention。** 真实作业固定 Qwen2.5-7B-Instruct、同一份完整初值、相同本机 8 卡、TP1/PP4/DP2、每微批 1、序列 64。旧日志逐 rank 确认选择 Flash，新 rank 报告也确认平台 Flash 且无回退。两套镜像实际导入同一 SHA 的供应商 Flash 扩展和 Python 接口。可以计量 Di-PS/后端接线改在哪里。现存旧实现把生产 layer-spec 和启动器作为未跟踪文件烘进镜像，没有对应的单独父子提交，故仍缺“在旧版新增同一功能”的总代价。以下只检查沐曦本机证据，未连接其他机器或占用 GPU。

## 真实调用链与完成标准

验收由三个层次组成。输入/权重几何、dtype、因果和梯度形状一致；正确执行训练中的 Flash 前向和反向；Worker 在连续三轮 PS 参数交换中使用 v2 继续训练。最后一项已有两套全链路记录，独立的注意力输出和 dQ/dK/dV 数值对照须用固定 Q/K/V 单算子试验。整模型损失和 PS receipt 无法代替该试验。

| 证据 | 旧 dlhetero + MetaX Megatron | 重构三机仓的对应事实 |
|---|---|---|
| 工作树与实际入口 | Worker 镜像 eeaa671ffdb99f18eab8f86899076b31f9575e63f5b80a1b5cbf8fa5984d2370，/root/workspace/dlhetero@1c9eebbf568c517acb11235a576cefbd9c651252 有已暂存与未暂存改动；实际 /root/workspace/Megatron-LM-3dps，mx/master-0.12.0@46db178e57ce5d48581c70ec197b1686ec234516，8 个 tracked 文件另有工作树修改。run.sh:59–66 记录镜像、绑定、PYTHONPATH、实际工作目录与 /output/launcher.sh；该目录中的 pretrain_probe.py 是带观测的原入口。 | 固定 bd4c787 和镜像 912c1213ff84d82807907cf82690e6eef9ffdee1e2303c15bfeb3b6081d3f53d。modern/r2/runs/worker1/training/rank-0.json 记为 Megatron、MetaX、platform-flash、BF16、TP1/PP4/DP2，三步 baseVersion 0/1/2。 |
| 注意力选择 | launcher.sh:4–5 设置 NVTE_FLASH_ATTN=1、NVTE_FUSED_ATTN=0，:111、154、298–300 同时指定 use-flash-attn、MindSpeed 的 qwen3_spec、attention-backend flash、distributed-backend nccl。pretrain_probe.py:99–100 在有 --spec 时直接 import 指定 spec；不能从参数 transformer_impl=transformer_engine 推断使用默认 TE spec。实际 mindspeed_llm/tasks/models/spec/qwen3_spec.py:40–42 将 QKV、核心注意力、输出分别绑定到 TEColumnParallelLinear、TEDotProductAttention、TERowParallelLinear；:49–50 对 MLP 又选择 use_te=False。 | src/di_ps/backends/megatron/platform_flash.py 的 PlatformFlashAttention 把调用交给平台注册的 attention；src/di_ps/platform/flash_ops.py:8–17 CudaCompatibleFlash 直接导入 flash_attn_func，传入 causal=True、实际 dropout 和 softmax_scale。平台名、后端形状布局与供应商算子各有明确入口。 |
| 外部执行 | fork 的 megatron/core/extensions/transformer_engine.py:656 的 TEDotProductAttention 继承 TE 的 DotProductAttention。安装包 transformer_engine/pytorch/attention.py:94 将 flash_attn_varlen_func 导入为 flash_attn_forward_func；:5221 FlashAttention、:5450–5484 的条件分派、:7985–8007 选择并执行 Flash。是否进入内部 varlen、packed 或特定 binary entry 需要运行时调用记录。 | wheel-comparison.json 给出旧新 FlashAttention 2.6.3+metax3.0.0.3torch2.4 的 flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so（2,834,038,288 字节）SHA 均为 46fa63dd2f67899e7c34bcf13d8b85c26728c6eec6b57b1deb59cba6ca22f0fd。flash_attn/flash_attn_interface.py 也相同，SHA 42d61c129930284afb149464eed3d5ca4560e2f58fea5c44d65621a9d81787e4。TE 1.10.0+8304d73.maca3.0.0.5 的 Python attention.py SHA 同样匹配。因此固定的是实现包字节；不同入口仍可能选择不同编译内核。 |
| 实跑证据 | qwen25-pair/legacy/runs/q25-legacy-aligned/worker.log:1069 报 batch=1、28Q/4KV、head_dim=128、q/k长度64、dtype=bfloat16、causal、bshd_bshd_bshd。:1070–1074 清楚记录 Fused 和 Unfused 不可用、Selected backend = FlashAttention、Running with FlashAttention backend；八个 rank 各有一份选择/执行记录。audit.json 的三次本地更新和 v1/v2/v3 发布 PASS。 | same-job-attention.json 及该新 rank 原始结果；更严格的端到端比较见 ../.. 下 qwen25-pair/reference/REFERENCE-SUMMARY.md、V1-ANOMALY.md。旧 aligned 首轮出现 128 个未解 FC1 异常，故不能声称整训练已逐值同等正确。 |

## 历史中哪些行可以计量

- 旧 dlhetero 的 0ede6b1e467211c501f722d24754ced0ed6bb58d→f8775aec8e759244fb4ad505c47f4cb64e812ae4，标题条目为 support muxi megatron with llama3 8B。父提交 3dps 下只有 .gitkeep，子提交同时新增 30 个文件、+6590/-0，包括 launcher、PS/Worker/master、通信协议及生成代码。这个数字是第一套 3dps 的脚手架和实现总和，不能当单项卡适配或 Flash 接入成本；与当前 Qwen2.5 不同模型。逐文件见 legacy-commit-and-wheel.txt 与 parent-and-flags.txt。
- 可从旧生产物直接核查两份资产。实际 vendor fork中的 qwen3_spec.py（SHA 673798ab630c9d1325da965a421eae54c9679b20a5a73f60c1065be938aaf4fe）和 train_qwen3_8B_3dps.sh（SHA ce802c7182eb76536bec869f20b3897dc1feb2d9003b6198896d67bf6fea60ea）均被 git status 标为 untracked。不清楚是修改既有模板还是新写，不能按其全长计工。旧训练补丁 pretrain_gpt.py 工作树仅 +2/-0，导入 param_server 并 apply_patches；megatron/training/training.py +25/-6 为同步等训练改动，tokenizer、采样、数据集与参数亦有改动。这是现存未提交状态，不能自动计为硬件工作。
- 同一 vendor fork 的实际共同祖先是 d580efc68a9f0dbf1945f834f6f6200cd01d3343。7094270c→da9fa559 的标题为 foundamental support for metax，其中 megatron/core/transformer/dot_product_attention.py 的厂商本地 FlashSelfAttention 确实出现于后续树中。但是实际 spec 的 line 41 使用 TEDotProductAttention，没有选择此本地 DotProductAttention。不能把厂商这一分支实现计入此次 Qwen2.5 的活跃旧接线。另 12cecead→5b30bb0e 在 TE adapter 增 +3，通过 te_flash_backend==asm 设置 MHA_USE_BLAS 等，本次实跑 te_flash_backend=cuda，不能计为必需修改。
- 新版 574b847→9c84e2f 初次加入 src/di_ps/backends/megatron/platform_flash.py +72 行，属于同时恢复 BF16 训练与优化 PS 的较大提交；5f817ff→93d081d 在该文件 +8/-1，是后来的昆仑变更。e2d3e53→3b57e3c 中同文件 +10/-44，src/di_ps/platform/flash_ops.py +44/-0，把供应商操作移入平台契约。只计指定文件在各边实际行数；不是三次 MetaX 移植，也不是整个硬件接入成本。

## 对另外两个候选的排查

**PP 通信。** 旧冻结实跑 PP4、overlap_p2p_comm=False、use_sdma_pp_comm=False、variable_seq_lengths=False。megatron/training/arguments.py:1277 根据 overlap 标志派生 batch_p2p_comm；core/pipeline_parallel/p2p_communication.py:364–366 选 _batched_p2p_ops，:174 最终走 torch.distributed.batch_isend_irecv。bbc75806→dd545d84 在这一文件 +37/-16，增加可选的 isend_sdma/irecv_sdma；未命中本次配置。88fc80c8→4fb04ad3 的 +163/-72 加入 NDtimeline，ce05ced2→68a43222 的 +2/-2 调整该工具；都不能直接计为本次批量 P2P 的移植需求。新端 Megatron decoder.py:205–206 也按 overlap 配置 batch。PP4 训练成功说明可用的端到端选择，不提供三轮中具体 P2P binary 调用的逐次证据。预训练 get_batch 对中间 PP stage 返回空，只在首/末段取数据；旧 dirty utils.py 的另一个 +1/-1 只修 dualpipev 分支返回。不能把 PP 的一般调用路径归于设备。

**设备与通信环境。** 旧 megatron/training/initialize.py:295、316、339 调 torch.cuda.set_device(local_rank) 和 init_process_group，实际参数 nccl；同仓旧版厂商脚本设置 MACA_PATH、CUCC_PATH、LD_LIBRARY_PATH、MCCL_FAST_WRITE_BACK 等。新作业的多机协议仍建立在 MACA 的 CUDA 兼容层和 MCCL 之上。旧程序采用标准 PyTorch CUDA/NCCL 名称并不证明用了 NVIDIA 卡；也不能把应用层没有直接出现的驱动与集合通信实现算作免除的接入工作。旧 MCore 的 initialize.py 在 d580efc 至 46db178e 总 +29/-1，混有 DualPipeV 和 ZB 特性，未发现一条旧 Di-PS 提交只为本次训练新增设备选择与 NCCL 初始化。

## 如何复核

所有文本与 JSON 均由本机冻结的镜像和既有历史运行只读采集。frozen-working-trees.txt、vendor-histories-and-diff.txt 保存 commit/分支与未提交改动；old-attention-entry.txt、concrete-flash-spec.txt、executed-te-code.txt、backend-entry-points.txt 为调用链；selected-flash-receipts.json、same-job-attention.json 给出原始运行路径、行号及 SHA；wheel-identities.txt、modern-wheel-comparator.txt、wheel-comparison.json 为 wheel 与二进制哈希；baseline-diff.txt、vendor-specific-commits.txt、initial-tree-and-device.txt、pipeline-device-batch.txt、parent-and-flags.txt 给出 Git 父子边与分支条件。可用 Git numstat 重算行数，不据此推算人日。
