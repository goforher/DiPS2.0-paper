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
