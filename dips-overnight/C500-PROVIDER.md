# 新版硬件接入与 BF16 因果 GQA Flash

**证据支持新版有可替换的 Flash 算子接口，并在真实的沐曦、华为、昆仑运行中生效。尚无接口形成后向第五种实体硬件增加同等功能的配对提交。** 因此可报告差异集中在哪些模块、哪些变更已发生，以及依赖供应方完成的工作。现有数据不能估算接入任意新硬件所需工时或行数降幅。

## 直接测量与实现依据

冻结新项目为 Di-PS-Distribute-3nodes@bd4c787c18240215ad84a7c34615bc1ec734442f，分支 feat/megatron-bridge-integration。运行源码审计使用 Git 对象。工作树整体已有改动，硬件平台目录与平台 Flash 公共模块对该提交无工作树差异。source-and-history.json 包含分支状态、每个直接父、逐文件统计和实际训练 rank JSON 的校验和。history/ 逐事件留存完整 numstat 和针对相关文件的原始 diff；表中只给能够解释其职责的独立文件或改动片段，不把整仓提交总量当成硬件接入成本。

| 改动事件 | 可核查的源码和判断 |
|---|---|
| 574b847 → 9c84e2f | 新建 backends/megatron/platform_flash.py（+72/0），在实际 DotProductAttention 子类判断 Torch 形态并导入沐曦兼容 flash_attn_func 或昇腾 npu_fusion_attention。还要修改模型构建、运行验证、BF16及PS等内容。这是一个混合提交。 |
| 5f817ff → 93d081d | 在尚无 HardwareProvider 时实现昆仑能力。platform_flash.py +8/-1，在通用模块引入 sys.modules['torch_xmlir'] 识别 Kunlun，既有兼容的 flash_attn_func 可以直接使用。backends/training_runtime.py +21/-1，处理 XCCL 不支持 eager device_id、PP/DP/TP 小组预热及新 backend 工厂。单独变更中还含 worker/master 准入、原生 optimizer 和一套训练后端。另一支 d3bccf2 不在当前 HEAD 祖先中，不与该提交叠加。 |
| e2d3e53 → 3b57e3c | 第一版 HardwareProvider 与 MegatronHardware，platform/providers.py +116/0；platform/builtin_hardware.py +133/0，直接把已存在的 cuda、metax、ascend、kunlun 注册为内建。旧公共 platform_flash.py +10/-44；新 platform/flash_ops.py +44/0，把厂商签名/掩码差异转移到平台适配器。公共类仍处理 dtype/布局校验与转换。这个提交包含镜像交付、测试及全尺寸硬件结果，不能当成再接入一块新卡的成本。 |
| b87ea20 → 1c37c80 | 注册接口并未冻结。providers.py +24/-4，令 megatron 可选，新增 device_services 和 parameter_staging。触发差异为非 Megatron 的运行时需要自行选择/同步设备，以及不能使用 CUDA 默认 staging 池的环境；platform/device_services.py +46/-5、builtin_hardware.py +8/0。platform_flash.py +5/-3 改走有无 Megatron 的显式 capability 检查并保留同一 flash_factory。此提交中的后续外部硬件例子为测试替身，不能计为第五个实体设备接入。 |
| affaccd → cbfe31e | 沐曦 P2P 与小页启动配置是另一个可归因的部署层实例。实际改动集中于 example/legacy-backend-bridge/run.py、消融程序及说明，无 src 下硬件核心改动。MCCL_P2P_DISABLE、MACA_SMALL_PAGESIZE_ENABLE 影响通信与分配；不能将该提交算作注意力内核的实现。 |

## 从实跑入口到厂商内核

- Process launcher 在 src/di_ps/backends/worker_backend.py:286 为非 CUDA 的 Megatron Worker 指定 di_ps.training.megatron_entry。该入口 :11–17 配置 runtime 后调用 training/tp_run_worker.py:106 的 run。后者 :110 从真实 RANK 与 LOCAL_RANK 确定物理设备，:119 创建训练 runtime。先前本机 Qwen2.5 实验开 DI_PS_ISOLATE_OPTIONAL_PACKAGES，backends/platform_runtime.py 通过 legacy_platform.configure_current_runtime 隔离可选的 Apex/Transformer Engine，再调用同一个 training/megatron_runtime.configure_runtime。该处 :60–98 调 provider 的 validate/before_import/initialize/after_import；:113 写入选出的 collectiveBackend。
- src/di_ps/backends/megatron/hot_path.py:102 在 use_hardware(manifest.platform) 的上下文构造模型；decoder.py:261–264 把真实 Megatron 注意力层 spec 的 core_attention 设为 PlatformFlashAttention。hot_path.py:142–151 从模型内真正构造的对象记录实现/平台，并检查至少有一个该类。
- src/di_ps/backends/megatron/platform_flash.py:14–19 从 active_hardware 取得可信注册的 megatron_hardware(...).flash_factory；:31–47 要求实际 BF16 与隐式因果 mask，拒绝任意 attention bias、packed THD 或非因果序长，SBHD→BSHD、保留 Q/K/V 各自 heads 并 contiguous，送给回调再转回、铺平 heads。这里的 attention_bias 指加到注意力分数的偏置，与 Qwen2.5 在线性 Q/K/V 投影层使用的 bias 不同。
- platform/builtin_hardware.py:77–80 给沐曦返回 CudaCompatibleFlash；platform/flash_ops.py:8–17 通过厂商 torch 兼容包调用 flash_attn.flash_attn_func(...,causal=True)。实际镜像包为 torch 2.4.0+metax3.0.0.3 与 flash-attn 2.6.3+metax3.0.0.3torch2.4；编译/梯度/设备优化继续由外部发行包提供。昇腾在 :20–44 传 torch_npu.npu_fusion_attention 的 BSND、head_num、sparse_mode=3 与2048因果掩码，不影响公共模型层。已安装的 di_ps.hardware entry point 在本次镜像是空列表，实际运行走内建注册，详见 runtime-entry-points.json。
- providers.py:47、78–98 接收显式注册，或按名称从已安装软件包发现 di_ps.hardware 工厂，:119 返回可用 Megatron 扩展。使用外部 entry point 的机制有 CPU 测试覆盖；供应方包、镜像、资格名单及集群侧调度仍需分别配置。platform/megatron.py:14–36 对 vendor Worker 留有公共限制，例如单主机、无 VPP/overlapP2P、Flash 路径须 BF16 且 CP=EP=1。扩展接口不会自动放开这些准入条件。

## 数值证据及适用范围

1. 沐曦本地盘原始 archive，目前已查阅3种硬件、每种8 rank、headDim 64/128 的48份算子回执。每个 probe 使用固定 seed、BSHD 的 Q4/KV2、seq128、dropout0。platform/probe.py:14–52 的 CPU FP32 oracle 自行 repeat_interleave KV、构造因果掩码与 softmax，用同一上游梯度逐一核 output/dQ/dK/dV，rtol=atol=.02。均 PASS；沐曦 headDim128 的最大绝对误差分别 .007597、.010526、.012919、.021287（混合相对+绝对容差，最后一项仍通过）。探针显式记录 deviceKernelTrace=NOT_COLLECTED，不能由这个结果声称抓到了底层 kernel trace。
2. 独立的真实全尺寸 Qwen3-8B job image-full8b-20261120-r1，24 rank、每 Worker TP1/PP4/DP2、16步、4次同步；逐 rank 验证 fallbackReason=null，采用真实 PlatformFlashAttention。原始外层汇总脚本误把36层模型按32层检查，训练角色退出0，原总状态与收尾复核见原目录的 revalidation.json。算子 oracle 与训练验收属于不同检查。historic-flash-evidence.json 内保存每个原始文件路径、SHA、误差/算子/版本。原始 archive 位于当前磁盘，报告所关联 Git 版本不据此等同于旧 wheel 的唯一构建版本。
3. 此前本机 Qwen2.5 成功作业 8 rank 各三步、v0→v3、最后本地训练使用 v2。rank报告记录 BFloat16、MetaX、platform-flash、无回退、NCCL API、上下文 CP1/TP1/PP4/DP2。证据在 source-and-history.json；数值链路细节见 ../../qwen25-pair/modern/verification.json。训练的实现/回执并非底层芯片 kernel 追踪。
4. 此轮在冻结的 bd4c787 代码与现有镜像 CPU-only 环境重放完整 example/hardware-adaptation/test_hardware.py，最终 29 passed，0 skipped。首次只导出选定目录，缺少 tiny_model.py 和 deploy/platforms/requirements.txt，27过2失；补齐后 fixture 又引用 qwen3-30b-a3b/config.json，28过1失；从同一 Git 对象补齐全部 example 和交付夹具即全过。三组日志和 XML 均保留（full-hardware-tests*）。另有五个重点测试独立全过，含外部硬件工厂、Flash mask/dropout 以及错误算子拒绝。CPU 测试中的 example-gpu、spy 和 oracle 验证接口合同，不能代替实体新硬件运行。

## P2P 与设备绑定的边界

production training_runtime.py:134 通过 device_services.py:53–58 选定 LOCAL_RANK 的设备。training_runtime.py:162–169 调 provider.group_options 再初始化默认进程组；builtin_hardware.py:83–99 对 MetaX/NCCL 给 torch.device('cuda',device)，Kunlun/XCCL 省略该关键字并通过 warm_groups 对非单例 PP/DP/TP 组加 barrier。选当前设备与给 init_process_group 提供 device_id 是两件单独的工作。平台训练例的 global collectiveBackend='nccl' 是 PyTorch 兼容 API 的标识，不能由该字符串独立证明某次内部通信走 P2P 还是 socket。

普通 PP 激活收发不经过 HardwareProvider.flash_factory。项目 backends/megatron/runtime.py:95–154 的 pipeline_step 交给外部 Megatron get_forward_backward_func()；decoder.py:205–206 在 overlapP2P=false 时选择 batch_p2p_comm=true。外部 d580efc pipeline_parallel/p2p_communication.py:119–151 将 PP 组直接传给 P2POp；:345–382 使用 get_pipeline_model_parallel_group()。另一条非 batched 函数 :167–182 仅在 PP=2 且后端并非 ucc 时为一半收发选 WORLD。本次 PP4、普通非交错执行没有选此分支。项目 training/virtual_pipeline.py 以 scoped pair groups 覆盖上游一条函数，training_runtime.py:196–200 仅当 overlapP2P=true 安装。10种 parity/PP/backend 组合的 CPU spy 实测见 p2p-spy.json，使用实际镜像的函数体、模拟 collective API，没有在设备上发包。本轮主对照采用 BF16 GQA Flash。

用 Git 复核：git show -s --format='%H %P %s' <child>；git diff --numstat <parent> <child>；git show <child>:<path> | nl -ba。直接读取各次 history/*.focused.diff 可避免将测试、文档、其他模型/系统变更混入单个平台成本。
