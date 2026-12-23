# Qwen2.5 配对复核与复跑

## 直接核验交付包

在解开的 `qwen25-pair-evidence.tar.gz` 目录运行。偏置链回放只需 Python 3 和 NumPy。原始 tap 从两侧各自过程读取。旧侧在本机先把 Fused-GQA 层数据拆为 84 个名字；包内保存这 70 份阶段 NPZ 及其哈希。新版保存 8 个实际 rank 的 21 键阶段数据、PS 入站和发布数组。下列检查从这些值逐位比较，不占卡。

```bash
sha256sum -c SHA256SUMS
python3 -B compare/replay_bundle.py --old q25-legacy-aligned --modern r2
python3 -B compare/compare_bias.py --initial shared/initial-biases.npz \
  --old legacy/runs/q25-legacy-aligned/canonical-bias/published-v{1,2,3}.npz \
  --new modern/observations/r2/ps-published-v{1,2,3}.npz \
  --out /tmp/q25-pair-recheck
```

负控命令 `python3 -B compare/replay_bundle.py --negative` 仅在内存翻转一个实收 BF16 位，预期退出非零，指出 `model.layers.0.self_attn.k_proj.bias`。三轮外层数值可在解包目录用 `python3 -B compare/outer-replay.py legacy-aligned` 和 `python3 -B compare/outer-replay.py modern` 独立重算。需要 C99 编译器，结果写入解包目录的 compare 子目录。旧侧权重及裁剪系数取自留存原日志的三条收据，另附 PS 实存动量。两端均应三轮零位差，注入单点错误后三轮各检出一处。复核独立 HF 结果与整模发布数据的全部 339 项需访问留存于沐曦的大权重。

## 在沐曦复核正式产物

```bash
cd /data/di-ps/overnight-20261202/qwen25-pair
python3 -B compare/modern_full_install.py
bash compare/full.sh q25-legacy-aligned r2 1 aligned
bash compare/full.sh q25-legacy-aligned r2 2 aligned
bash compare/full.sh q25-legacy-aligned r2 3 aligned
bash compare/bias.sh q25-legacy-aligned r2 aligned
python3 -B compare/replay_bundle.py --output compare/aligned/bias-chain.json
python3 -B compare/recipe.py
python3 -B compare/make_results.py
```

完整旧侧初值是 `shared/init.pt`，独立 HF 目录为 `/data/di-ps/models/Qwen2.5-7B-Instruct`。旧每次的 v1 位于运行目录 `first-update/v1-model.pt`，v2/v3 位于 `ps_ckpt/ps_0/snapshot/{1,0}/model.pt`，其 `version.txt` 存更新前的 base。新版有序 FP32 PS 主权重与发布后的 BF16 布局见 `modern/observations/r2/ps-published-v*.npz`（全部 84 项 bias）、`ps-v*-bf16.npy`（全部 339 项参数）及 `ps-layout.json`。两组完整训练日志、快照和镜像版本留在原主机。旧完整循环以 `legacy/tools-aligned/run.sh` 为冻结启动入口；新版以 `modern/tools/container.sh` 为入口。复跑需同一 0–7 号卡空闲、独立新 run ID 及一份相应的旧 v1 保留观察器。保留现有运行目录，按旧后新的顺序执行。
