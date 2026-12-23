# 生产栈内核诊断与单次范数内复用的数值回归

已通过 3/3 项（两次原分配诊断、一项另行登记的调用内复用）。原数值 oracle 仍是上一轮相同源码、相同容差；诊断附加校验要求与三个完整生产栈双 Worker 先验逐位相同。

| 作业 | 规范元素数 | v0–v3 FP32 主权重/动量 | 实际 BF16 下载收据 | 三轮范数与裁剪 |
|---|---:|---|---:|---|
| diag-b1 | 7,615,616,512 | 各 4 份完整 SHA 均匹配 | 32 / 32 | 各候选平方范数、折合范数、clipScale 均精确匹配 |
| diag-b2 | 7,615,616,512 | 各 4 份完整 SHA 均匹配 | 32 / 32 | 各候选平方范数、折合范数、clipScale 均精确匹配 |
| scratch-c1 | 7,615,616,512 | 各 4 份完整 SHA 均匹配 | 32 / 32 | 各候选平方范数、折合范数、clipScale 均精确匹配 |

所有上行候选按 Worker、PP rank、规范张量名、字节数及原始 prepared 数据 SHA 对齐。每个谱系均保存原 oracle 对真正完整主权重、动量与接收值的摘要比较。离线标准库脚本只接收小收据，以相同候选和实际 clipScale 独立重算全部 257 种 FP32 更新，再对接运行时已取得的完整 SHA。不会重新扫描大模型。

理想 FP64 以同一 FP32 差值按真实模类出现次数归约，采用逐候选平方范数及权重平方折合；它是诊断标准，与原 per-tensor Torch FP32 数学契约的通过判据分开。

从解包根可用 python3 -I -S -B audit/regression.py --root . --out /tmp/ps-diag-numerics.json --require-all 重新生成同名 JSON 与 Markdown。输入 fixture 可替换为 audit/portable-fixtures/<tag>.json 的 {originalSHA256, fixture}，只移除 workers[*].token。
