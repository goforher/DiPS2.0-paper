# CPU PS 验证的复跑与证据边界

本轮只在沐曦 `ailab@10.201.6.9` 使用 CPU。没有 GPU 训练、Master 或跨节点连接。真实生产 PS 的本地版本发布不等于 Master 的全局确认；CPU 接收缓冲的完整回读也不替代 Worker 的 GPU 参数安装。

## 复跑同一实验

在指定主机上使用新的标签，已有目录会被启动器拒绝覆盖。先确认本机 CPU、内存及其他任务仍允许该负载，再执行。一次只跑一个作业，不并发启动两种环境。

```bash
ssh ailab@10.201.6.9
cd /data/di-ps/overnight-20261202/ps-service-audit
sha256sum -c decision/BASELINE-FROZEN.sha256
(cd tools-runtime && sha256sum -c FREEZE.sha256)
bash tools/run-replay.sh full 1 pscheck-one-new01
bash tools/run-replay.sh full 2 pscheck-two-new01
bash tools-runtime/run-replay.sh full 2 pscheck-runtime-new01
```

每次执行三轮完整上传、PS 更新、发布及回读，退出前完成独立数值检查；不能用程序仍存活或只出现 v3 代替最终 `complete.json` 与 `oracle.json` 的通过。先做小规模冒烟检查时，把 `full` 改成 `tiny`；小规模结果不是 7B 服务时间。

启动器固定镜像 `sha256:912c1213ff84d82807907cf82690e6eef9ffdee1e2303c15bfeb3b6081d3f53d`，不自动拉取镜像；容器使用 `--network none`、不传设备、CPU 0–159、内存节点 0–1。这是 80 个物理核的 160 个逻辑 CPU；默认 NUMA 与 THP 策略保持原样。基线和干预的客户端、监测器、数值 oracle 均运行于同一生产 Python。唯一干预改变 PS 子进程使用的 Python/Torch/NumPy/BLAS 组合，增加两个只读运行时挂载，未改生产 PS 源码或应用算法。

基线源码为 `layout-decision/source-bd4c787/src`，提交 `bd4c787c18240215ad84a7c34615bc1ec734442f`；合成候选生成器来自 `/home/ailab/fzg/git/simulation` 的 `73a811dcf6128737bb45677b68f3b3aa585ba080`。每次入场检查 529 个生产 Python 文件及生成器摘要。运行时变体还检查 29 个包、16,329 个文件的固定身份。证据包包含源码和摘要，不包含厂商镜像、完整 Python 虚拟环境或驱动；其他机器重跑需要先满足这些明确依赖。

## 固定输入与正确性契约

| 项目 | 约束 |
|---|---|
| 模型几何 | Qwen2.5-7B-Instruct 的 339 个 canonical 张量，7,615,616,512 个元素；每 Worker 每方向每轮 15,231,233,024 字节 BF16 |
| 来源 | 历史正式作业没有完整候选或连续 master/velocity，本实验明确使用同规模合成输入，不能称为历史训练输入回放 |
| 初始值 | seed=42，周期 257，按规范全局偏移生成 FP32 的 ((index+42)%257−128)/1024；初值可被 BF16 精确表示 |
| 候选 | Worker 1/2 分别对初值减 0.001/0.002，再按 BF16 round-to-nearest-even 取值；每轮重新上传同一 prepared 候选 |
| PS 状态 | FP32 master 和速度；初速度为零，v1、v2、v3 连续演化，不在轮间清零 |
| 外层更新 | 单 Worker 权重 1；双 Worker 各 0.5；Nesterov lr=0.8、momentum=0.9、clip=1，生产逐 canonical 张量 FP32 norm；NumPy 聚合，upload-reuse |
| 通信 | 每 Worker 四个 PP owner 客户端；真实 localhost TCP、完整帧与哈希、确认和回读；所有上传完成后统一进入提交屏障 |
| 验收 | 四版全部 FP32 master/velocity 的完整 SHA；所有 PP owner 的实际 BF16 回读 SHA；独立 FP32 更新及原裁剪契约；不以抽样点替代完整覆盖 |

单 Worker 只运行四个 CPU 传输 owner，以每轮 32,768 个贡献 token 代理旧八卡 DP2 的总贡献计数（单 Worker 归一化权重恒为 1）；双 Worker 每个贡献 16,384 个 token。没有第二套 DP 副本或 GPU 广播。manifest 的 H=128 只用于贡献预算及既有 H128 服务预测的配对，本轮不执行 128 个本地训练步，也不回放训练计算等待。

更新的独立 oracle 不导入 Di-PS 或 dips_sim，按全局偏移及 PP 顺序由 257 类周期流式重建全部元素，重新计算完整 SHA 并对接实际状态和回读。交付后的标准库轻量复核则只重算 257 类与频数、核对当时保存的完整 SHA 收据，不会重新读取已经释放的大数组。它在 PS 与客户端结束后执行，不与计时服务竞争。逐张量 FP32 Torch 范数另按全部真实张量长度复算；更高精度 FP64 结果仅作诊断，不替换原数值门槛。两种运行栈之间另做严格逐位比较，即使各端独立通过，也不能自动宣称两端相等。

## 计时口径

主表的纯 PS 服务取正式 totalSeconds，包含聚合、应用及少量工作区初始化与簿记。与旧预测对账时单独取两端 aggregateSeconds + applySeconds，排除这部分口径差。legacyNorm 和五个 NumPy 子项嵌套在 aggregate 中；clipDecision 嵌套在 apply 中。新增精确计时同时记录 monotonic 墙钟、进程 CPU 和调用线程 CPU。并发传输 rank 取最早开始至最晚完成的共同窗；同一进程的多线程 process CPU 区间有重叠，不能相加。

协议固有的逐帧哈希和有限性检查保留在传输计时内。本轮另在每版静止边界扫描完整状态及回读哈希。扫描单独记录并排除在服务阶段之外，但会触碰内存、影响下一版缓存与页面状态。因此不能把整次作业耗时当作历史训练 active wall，或据新 CPU 中位值改写旧布局优胜关系。监测器每秒读取 /proc、每五秒读取 NUMA 与大页信息，其自身 CPU 成本另列。

旧 Emulator 的计时区别：其 cpu_worker.py:175 在下载窗口内对收到的每块更新完整 SHA，没有本轮真实主机安装缓冲；本轮在窗口内 copyto、在窗口外扫描完整回读。历史摘要可以证明相同 BF16 输出，但不能据此认定端点计时工作也相同。生产/替代栈干预中的客户端始终相同。

生产源码切入点为：

- `src/di_ps/distributed/ps.py::handle/commit`：候选齐备、提交、聚合、版本发布；
- `src/di_ps/communication/wire.py::stream_cpu_tensors`：接收、哈希、有限性、BF16 解包和安装；
- `src/di_ps/training/legacy_ps_norm.py::weighted_norm`：决定裁剪的逐张量 FP32 范数；
- `src/di_ps/training/numpy_shard_numerics.py::NumpyShardNumerics.aggregateInto`：另一遍差分、候选范数、加权和与聚合范数；
- `src/di_ps/training/tp_run_ps.py::aggregate_uploads/_apply_legacy_nesterov`：服务收据、clip、FP32 动量及参数应用。

`tools/production_ps.py` 是观测包装，`tools/replay_clients.py` 负责真实帧，`tools/replay_oracle.py` 是独立验收；已冻结的差异和源摘要可直接核查。`decision/combined-order.tsv` 记录全部九次顺序。唯一干预与在先登记见 `decision/RUNTIME-INTERVENTION-PLAN.md`。

## 证据重算

解包后运行 `python3 -I -S -B decision/verify_bundle.py --root .`，会校验 SHA256SUMS，并从原始收据重算历史边界、九项服务表、全部数值比较和 CPU/内存记录。该入口只需 Python 3.10+ 标准库，不启动 PS、训练或网络。

如果只复核数值，使用：

```bash
out=$(mktemp -d)
python3 -I -S -B analysis/numerics.py --root . --out "$out/numerics.json" --require-complete
cmp analysis/numerics.json "$out/numerics.json"
cmp analysis/NUMERICS.md "$out/NUMERICS.md"
```

临时认证字段在交付副本中移除，原 fixture 的 SHA 保留；数值输入、原始观测与本机原档均不因此改变。包内另提供逐阶段和资源统计的轻量重算入口及最终校验收据。完整重跑依赖现存镜像和冻结运行时；轻量复核只对已有观测重新计算，不会冒充再次实际运行 PS。


