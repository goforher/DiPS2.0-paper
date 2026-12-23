# PS 运行栈数值核验

已验收 9/9 项。每项均须有原 oracle 的成功收据，且通过独立逐模类 FP32 更新重算。未完成项不参加数值对照。

| 作业 | v1 旧版范数相对 FP64 理想值 | v2 | v3 |
|---|---:|---:|---:|
| baseline-b1 | -4.4658% | -3.3478% | -2.2942% |
| runtime-b1 | -4.4658% | -3.3478% | -2.2942% |
| baseline-a1 | -4.9434% | -3.6088% | -2.8842% |
| baseline-a2 | -4.9434% | -3.6088% | -2.8842% |
| runtime-b2 | -4.4658% | -3.3478% | -2.2942% |
| baseline-b2 | -4.4658% | -3.3478% | -2.2942% |
| baseline-b3 | -4.4658% | -3.3478% | -2.2942% |
| runtime-b3 | -4.4658% | -3.3478% | -2.2942% |
| baseline-a3 | -4.9434% | -3.6088% | -2.8842% |

“旧版范数”指生产代码保留的逐张量 Torch FP32 路径。先按各候选分别求平方和，再用贡献权重的平方折合并开方。理想值使用同一组 FP32 差值，按 257 个模类的全模型数量在 FP64 累加。它是诊断量，原 oracle 另用独立逐张量 FP32 标准核验裁剪。表中误差适用于本次固定合成权重。

| 组别 | 已验收重复对数 | 四版本 master、动量、BF16 全部 SHA 一致的对数 |
|---|---:|---:|
| baseline-2worker | 3 | 3 |
| runtime-2worker | 3 | 3 |
| baseline-1worker | 3 | 3 |

| 基线 / 替代栈 | 版本 | 前版 master 同 | 候选范数 / 最终范数 / clipScale 精确同 | master / 动量 / BF16 变位元素 | 三者 max abs | 三者 RMSE | 三者最大 ULP |
|---|---:|:---:|:---:|---|---|---|---|
| baseline-b1 / runtime-b1 | 0 | — | — | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| baseline-b1 / runtime-b1 | 1 | 是 | 是 / 是 / 是 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| baseline-b1 / runtime-b1 | 2 | 是 | 是 / 是 / 是 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| baseline-b1 / runtime-b1 | 3 | 是 | 是 / 是 / 是 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| baseline-b2 / runtime-b2 | 0 | — | — | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| baseline-b2 / runtime-b2 | 1 | 是 | 是 / 是 / 是 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| baseline-b2 / runtime-b2 | 2 | 是 | 是 / 是 / 是 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| baseline-b2 / runtime-b2 | 3 | 是 | 是 / 是 / 是 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| baseline-b3 / runtime-b3 | 0 | — | — | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| baseline-b3 / runtime-b3 | 1 | 是 | 是 / 是 / 是 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| baseline-b3 / runtime-b3 | 2 | 是 | 是 / 是 / 是 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| baseline-b3 / runtime-b3 | 3 | 是 | 是 / 是 / 是 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

| 已完成的替代栈作业 | PS 实测 Torch / NumPy | 入场重验文件 / 包 | 实际 PS 解释器 | 客户端、监测、oracle 实际解释器 |
|---|---|---:|---|---|
| runtime-b1 | 2.6.0+cpu / 2.2.4 | 16329 / 29 | /home/ailab/.local/share/uv/python/cpython-3.12.12-linux-x86_64-gnu/bin/python3.12 | /opt/conda/bin/python3.10 |
| runtime-b2 | 2.6.0+cpu / 2.2.4 | 16329 / 29 | /home/ailab/.local/share/uv/python/cpython-3.12.12-linux-x86_64-gnu/bin/python3.12 | /opt/conda/bin/python3.10 |
| runtime-b3 | 2.6.0+cpu / 2.2.4 | 16329 / 29 | /home/ailab/.local/share/uv/python/cpython-3.12.12-linux-x86_64-gnu/bin/python3.12 | /opt/conda/bin/python3.10 |

替代栈每次真实启动前都复核同一份包/二进制指纹，SHA256 为 9bad0cb68b3c4ec5fed58055499535003087960301457dc6a0c4943302755589。原监督解释器、硬件、数据和原验收门限一致。PS 切换的是整个当前 CPU 运行栈组合。

每个元素按该模类在规范全模型中的出现次数计数。各 Worker 对同一发布权重的重复下载只计一次。每轮先连接到真正测得的 FP32 master、velocity 和所有 PP 回读 SHA，再比较状态；另按独立候选与各自的实际 clipScale 重算更新，因而更新正确性与两栈算出同一 clipScale 是两个判断。如果前版 master 已分歧，下一版的范数差也包含输入状态差异。完整 clip、maxAbs、relative L2、RMSE、ULP、输入指纹和源收据 SHA 见 numerics.json。
