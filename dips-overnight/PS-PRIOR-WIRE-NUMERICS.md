# H128 归档与真实 PS 回放的数值对照

旧 Emulator 保存了每次下载的原始 BF16 字节 SHA256。对照取自真实 PP 接收进程的 transfers[download].digest（simulation@73a811d 的 src/dips_sim/cpu_worker.py:126、:173、:193），按版本、Worker、rank 和字节数匹配新版 CPU 接收缓冲的完整 SHA。另存的 installed.digest 对多个摘要再散列，不能直接参与这次对照。旧 cpu_worker.py:175 在下载 elapsed 计时内对每块接收值执行 sha.update，:193 返回整个 owner payload 的 digest。当前 CPU 回放在下载窗口内将 BF16 数据 copyto 到独立接收缓冲，之后暂停计时再取完整 SHA。两者哈希覆盖可对账，下载秒数包含的客户端工作不同。

| 新试验 | 旧 H128 布局 | v0/v1/v2/v3 匹配的 PP 下载份数 | 每版应有 | 三轮逐候选平方范数 / 折合范数 / clipScale 精确相等轮数 |
|---|---|---|---:|---|
| baseline-b1 | h128-two4 | 8 / 8 / 8 / 8 | 8 | 3 / 3 / 3 |
| runtime-b1 | h128-two4 | 8 / 8 / 8 / 8 | 8 | 3 / 3 / 3 |
| baseline-a1 | h128-one8 | 4 / 4 / 4 / 4 | 4 | 3 / 3 / 3 |
| baseline-a2 | h128-one8 | 4 / 4 / 4 / 4 | 4 | 3 / 3 / 3 |
| runtime-b2 | h128-two4 | 8 / 8 / 8 / 8 | 8 | 3 / 3 / 3 |
| baseline-b2 | h128-two4 | 8 / 8 / 8 / 8 | 8 | 3 / 3 / 3 |
| baseline-b3 | h128-two4 | 8 / 8 / 8 / 8 | 8 | 3 / 3 / 3 |
| runtime-b3 | h128-two4 | 8 / 8 / 8 / 8 | 8 | 3 / 3 / 3 |
| baseline-a3 | h128-one8 | 4 / 4 / 4 / 4 | 4 | 3 / 3 / 3 |

每 Worker 每方向每轮 15,231,233,024 字节。旧单 Worker 有 16 个带 SHA 的下载和 12 个 digest=null 的上传；双 Worker 有 32 个带 SHA 的下载和 24 个 digest=null 的上传。1×8 的 CPU 运行只有四个 owner 和归一化贡献计数；无第二个 DP 副本。两端使用同一合成输入生成定义。旧记录不足以验证实际入站的完整原始 BF16 字节，亦未留逐版 FP32 master 或 velocity 的全量值/摘要。BF16 投影会丢失精度，等投影不能推出等 FP32 master，动量也不能从投影唯一反推。

| 另查的旧正式 GPU 训练 | 带下载动作的 rank 记录 | 其中非零字节 | 下载摘要字段 |
|---|---:|---:|---|
| h16-a2 | 32 | 16 | 0 |
| h128-b2 | 32 | 32 | 0 |
| h128-b3 | 32 | 32 | 0 |

这三个正式训练的 rank 收据记录了传输、帧校验用时及字节数，没有保存下载 payload 的完整 SHA，也没有最终 parameterDigest 或 installed 摘要列表。不能据此做上述逐版哈希对照。

可用标准库运行 python3 -I -S -B analysis/prior_wire.py --root . --require-complete。历史原件位置与 SHA 见 analysis/offline-inputs/prior-wire-manifest.json。12 个历史 Worker rank 归档保持原字节；两个旧 PS 结果与服务阶段复核共用 prior-ps 副本。新试验严格在 complete.json 与原 oracle 均通过之后纳入。每个实际 SHA、字节数和裁剪值见同名 JSON。
