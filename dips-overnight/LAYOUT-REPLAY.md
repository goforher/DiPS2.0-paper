# 在沐曦复核 Qwen2.5 布局实验

所有命令在 `ailab@10.201.6.9` 上运行。原始冻结目录为 `/data/di-ps/overnight-20261202/layout-decision`。离线复核使用证据包的独立解包目录。报告中的 A 是 `one8`，B 是 `two4`。

## 从收据重算，无需占卡

在解包目录执行下列命令。默认 Python 需为 3.9 或以上。权重保留在沐曦的原始模型目录。原始时戳保存在每次作业的 `jobs/<tag>/runs/worker*/training/rank-*.json` 与 `jobs/<tag>/ps-events.jsonl`。

```bash
sha256sum -c SHA256SUMS
sha256sum -c REAL-SHA256SUMS
(cd metrics && sha256sum -c SHA256SUMS)
sha256sum -c decision/seal.sha256
sha256sum -c decision/PLAN-INPUTS.sha256
tmpdir=$(mktemp -d)
python3 -B decision/scores.py > "$tmpdir/actual-scores.json"
cmp "$tmpdir/actual-scores.json" decision/actual-scores.json
python3 -B metrics/parse.py jobs/formal-b1 "$tmpdir/formal-b1.json"
python3 -B decision/error.py
cmp decision/PS-ROUNDS.tsv LAYOUT-PS-ROUNDS.tsv
python3 -B decision/report.py
```

六次作业的次序与实际退出时间见 `control/proposed-run-sequence.json`、`control/formal-queue-timeline` 及各次的 `start-utc/end-utc`。每个 Worker 的每轮上行完成、PS 接纳、开始聚合、结束、发布和回读时刻保存在 `LAYOUT-PS-ROUNDS.tsv`。按轮 PS 计数时请按作业、version 去重，双 Worker 各有一行。确认生产时间戳的采集处见 `metrics/METHOD.md` 和包内三个冻结源码文件。

## Planner 与 Emulator

当前版本和运行时依赖在上述沐曦目录。以下命令只用本机 CPU 与环回网络。两次全尺寸 Emulator 要依次独占同一台主机的 CPU 和足够的主存，避免与真实作业并发。

```bash
cd /data/di-ps/overnight-20261202/layout-decision
sim=/home/ailab/fzg/git/simulation
git -C "$sim" rev-parse HEAD
for shape in one8 two4; do
  PYTHONPATH="$sim/src" "$sim/.venv/bin/python" -B -m dips_sim plan \
    --spec "tools/planning/production-matched/timed-input/$shape.json"
done
```

如需重新运行匹配生产路径的 Emulator，可使用以下命令。另建工作目录以保留原始预测与 SHA 清单，输入沿用冻结的 timed-input。默认内核结果的复核方法相同，改用上一级 `tools/planning` 的文件。真正的 CLI 参数与版本写在每次的 `*.driver.json` 中。

```bash
original=/data/di-ps/overnight-20261202/layout-decision/tools/planning/production-matched
prediction=$(mktemp -d /data/di-ps/overnight-20261202/layout-repredict.XXXXXX)
cp "$original/run-native.py" "$original/parse-native.py" "$prediction/"
cp -r "$original/timed-input" "$prediction/"
python3 -B "$prediction/run-native.py" one8
python3 -B "$prediction/run-native.py" two4
python3 -B "$prediction/parse-native.py"
```

## 重新运行真实布局

先确认该主机八张 C500 仍在本次分配内且全部空闲。每次单独启动一个新容器，其中 Master、PS、Worker 均使用环回。以下命令只在原沐曦实验目录执行。每次使用新标签，`run.sh` 持全机作业锁、检查空卡、拒绝覆盖已有作业，并要求 `two4` 已有封存门闩。使用 `solo4` 和 `solo4hi` 可重跑单四卡先验。

```bash
cd /data/di-ps/overnight-20261202/layout-decision
sha256sum -c decision/seal.sha256
mx-smi
trial=$(date -u +%Y%m%d%H%M%S)
for shape in one8 two4; do
  tag="recheck-$shape-$trial"
  bash tools/run.sh "$tag" "$shape" || exit 1
  python3 -B tools/verify-run.py "$tag" || exit 1
  python3 -B tools/memory.py "$tag" || exit 1
  python3 -B metrics/parse.py "jobs/$tag" "metrics/$tag.json" || exit 1
done
```

宿主驱动、Docker 镜像、四分片模型、固定数据集位置和源码身份见 `provenance/runtime-identity.json` 与 `tools/container.sh`。权重路径为 `/data/di-ps/models/Qwen2.5-7B-Instruct`。封存输入与正式作业目录保持原样即可复核。本次主结果专指三轮、全员同步、每轮传全量权重的固定工作量。
