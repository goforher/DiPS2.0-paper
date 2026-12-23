# 两次旧端首轮 PS 裁剪复核

沐曦单机归档，比较 Qwen2.5-7B-Instruct 的 `qwen25-pair/legacy/runs/fc1-aligned-first` 与 `fc1-ceoff-first`。两者均为旧端首轮；下表不外推到相似名称的其他运行。全部数值计算使用 CPU，未启动训练。

| 首轮 | PS 上报平方范数 | Master 范数 | Master 浮点系数 | PS 实际 FP32 系数 | layer 3 FC1 平方和，FP64 诊断 |
|---|---:|---:|---:|---:|---:|
| aligned | 2.647038221359253 | 1.626972102206812 | 0.6146383112564116 | 0.6146383285522461 | 2.457198857885315 |
| ceoff | 0.19354532659053802 | 0.43993786673863167 | 1 | 1 | 0.0036955189901114113 |

把 aligned 的 layer 3 FC1 单张量范数替换为 ceoff 对应值，维持其余 198 个张量及 PS/Master 计算顺序，反事实上报平方范数恰为 0.19354532659053802，裁剪系数回到 1。核对原始日志可看各自 `master.log` 中的 `recv_group_norms`、`Group norms`、`send step signal`，以及 `ps.log` 中的实际 `weight_factor` 和 `clip_coef`。

## 原始观测和反演边界

- 每组都有相同初始 BF16、首轮完整 FP32 PS 主权重及 FP32 SGD 的首次动量缓冲。旧 PS 的 snapshot/0/version.txt 记的是请求版本 0；该槽模型是首次更新发布的 v1。aligned 的 ps.log 第 230 行记录 version=0 请求，master.log 第 71 行记录发布 v1，ps.log 第 358–360 行记录随后落盘。直接入站观测包括 28 个 QKV bias 共 129,024 点（`bias-raw/received/v1/ps/layer-*.npy`），以及 layer 0 FC1 的 384 点（`fc-ps.jsonl`）。在 129,408 点中，2,264 点的初值和上行值不同。1,701 点的差为非零二的整数次幂，逐点用首次动量除以该差，各组分别得到唯一 FP32 缩放系数。系数估计不读取已记录 norm 或 clip。全部 129,408 个入站点的预测动量与磁盘位型相同。
- 单 PS、单组，组权实测为 1。逐坐标用首轮关系 `m = RN32((x - u) * c)` 筛选 BF16 入站候选 `u`，其中 `x` 为初始浮点权重，`c` 为上一步由真实入站样本推出的系数，`m` 为保存的动量。相邻 BF16 可行或初始近似不符时，对可表示的所有有限 BF16 范围做单调二分定界。覆盖 199 个张量、7,615,616,512 个参数。再用首轮 Nesterov 的融合乘加 `fmaf(-0.8f, fmaf(0.9f,m,m), x)` 检查全部发布 FP32 位型，每组均为零错。
- 两组可行解均覆盖全模型。aligned 的 105 个坐标允许多个 BF16 位型（含正负零），28 个允许数值不同的 BF16；ceoff 相应为 104、27。最终 FP32 裁剪前伪梯度有歧义的分别为 1 和 0。aligned 唯一坐标 `output_layer.weight` flat 484652482，两可行值为 −1.0989510457193319e−7 和 −1.0989509746650583e−7，逐一重算得到完全相同的张量范数和全局裁剪系数。
- 最终归档的 Worker checkpoint 已装入 v1，不能充当 v1 前的完整上传。除 129,408 个观测坐标外，以上是用全量真实初值与真实动量约束的事后重建，不能说曾抓包保存全量入站。用日志裁剪系数反除后再与该日志比对会构成循环，本次独立用观测入站确定系数；完整上传仍有上述舍入歧义。

## 坐标及排除项

两组逐一比较可行的裁剪前梯度。检查 ceoff 唯一伪梯度乘 aligned 的实测缩放后能否匹配 aligned 真实动量，5,180 个坐标必然不同。它们都属于 `decoder.layers.3.mlp.linear_fc1.weight` 的 `model.layers.3.mlp.up_proj.weight` 半区，落在 11 个不连续行和 39 个连续区段。native flat 的首末为 135480064、135618559，canonical 行范围 18857–18895（0 基）。已证实最大差为 0.09423828125。首点行 18857、列 1280 的初值为 0.0113525390625，ceoff 候选为该初值，aligned 候选为 −0.0220947265625，对应裁剪前差为 0 与 0.033447265625。原先观测的 layer 0 FC1 区间并非这两次运行的差异区。完整坐标、每点原值和反演值见 `layer3-fc1-changed.csv.gz`。以上可解释 PS 系数变化，不能判定差异在 Worker 的哪个阶段产生，或将其归因于 rank 配置。

## 实现与复现

冻结 PS 源码归档为 `legacy-tools/baseline/ps/dlhetero.source.tar.gz`（基线分支 master，提交 `1c9eebbf568c517acb11235a576cefbd9c651252`，另有同目录记录的工作区改动）。归档内 `3dps/param_server/ps/server.py` 第 316–320、446–457、488–497 行负责组内逐张量 FP32 差、逐张量 L2 和堆叠后的 L2 平方；第 631–644 行应用裁剪并作优化器更新。`ps/ps_store.py` 第 61–77 行保留接收字典顺序。`master/grad_penalty.py` 第 16–26、44–55 行接收分片平方并用组权平方聚合，`master/manager.py` 第 864–869 行计算 `min(1,1/(norm+1e−6))`，`proto/ps.proto` 第 22 行用 float 传输。每层的原生键序由同次保存的 4 个 PP Worker 的 state_dict 按源码组装恢复，完整次序在 `norm-input-key-order.json`。用实际 PyTorch 2.6.0+cpu、12 线程，逐张量作 FP32 norm，再堆叠取 FP32 L2 的平方，随后 Master 以 Python 浮点 sqrt。FP64 逐元素平方和仅用于按张量归因。两种求和精度在本数据确有不同，FP64 结果不能直接替代生产数字。

在沐曦宿主机执行 `bash /data/di-ps/overnight-20261202/platform-audit/clip/reproduce.sh <新的输出目录>`。训练输出以只读方式挂载，不向容器提供 GPU 或网络。每组的同名 JSON 存放逐键结果和数值核对，`cross-run.json` 存放逐组差异、歧义和反事实，`SHA256SUMS` 可核查本归档。
