# CPU PS 服务验证证据

从 **PS-SERVICE.md** 阅读结果，从 **PS-REPLAY.md** 查看重跑条件。REPORT.md 保留本轮首页和此前布局、模型及硬件审计的原结论。

解包后运行：

```sh
python3 -I -S -B decision/verify_bundle.py --root .
```

该命令只用 Python 3.10+ 标准库重算已保存收据，不启动 PS、GPU 或网络。它检查全部文件 SHA，重建三个历史案例、九项 CPU 服务分解、数值对照与资源统计。若要实际重跑 7B 规模 CPU PS，须在沐曦使用 PS-REPLAY.md 中固定镜像、源码及运行环境。

- jobs/：全部 CPU 原始时钟、PS 收据、完整状态摘要、输入摘要及原 oracle。每个正式作业的三轮都保留，慢样本未删除。
- analysis/：轻量重算脚本与结果；offline-inputs/ 含脱敏 fixture 和必要的旧原始收据、原路径与 SHA。
- source-bd4c787/：实际生产 PS 冻结源码。
- source-simulation/：simulation@73a811dc 的跟踪源码，供核查原 Emulator 与生成器。
- tools/、tools-runtime/：实验监督、真实 TCP 客户端、生产 PS 观测与独立数值 oracle；运行栈是唯一干预。
- decision/：在先顺序、冻结摘要、干预计划和完成后的核查程序。
- host-preflight/、control/、provenance/：主机条件、启动与退出记录、依赖身份、原计算 profile 保持冻结的核验。

原始 fixture 的临时认证 token 仅在交付副本中移除；数值字段、原文件 SHA 及本机原档均保留。完整合成状态可由周期257的位型、频数、真实张量几何和完整 SHA 重建；历史真实训练候选及连续 FP32 状态没有留存，不能由本包恢复。

本包不包含厂商镜像或完整 Python 虚拟环境。源代码、指纹和本机启动条件明确记录这些外部依赖；同一包的轻量复核与真正重新执行 7B PS 是两个不同的验证层级。

