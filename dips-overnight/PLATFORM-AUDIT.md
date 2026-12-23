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
