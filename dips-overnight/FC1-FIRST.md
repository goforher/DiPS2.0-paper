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
