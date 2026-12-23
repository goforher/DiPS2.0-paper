# 在沐曦重新核算 H 实验

工作根为 `/data/di-ps/overnight-20261202/layout-h`，宿主机为 `ailab@10.201.6.9`。证据包有 `layout-h/` 及所需的上一轮 `layout-decision/` 输入，完整 checkpoint 留在该主机。解包到全新目录即可复算，哈希文件中的路径以解包根目录为基准。

```bash
tar -xzf layout-h-evidence.tar.gz
sha256sum -c SHA256SUMS
sha256sum -c layout-h/decision/PRE-INPUTS.sha256
(cd layout-h && sha256sum -c decision/seal.sha256 && sha256sum -c REAL-SHA256SUMS)
(cd layout-h/metrics && sha256sum -c SHA256SUMS)
cd layout-h
python3 -B decision/score.py
python3 -B decision/report.py
```

`score.py` 逐 rank 重算真实 optimizer 步、基版本、token 和完整上下行，按正网络字节 rank 的最终安装时刻计分。每个 H 每布局有 3 个独立重启，决策只用三次中位数。比较某一个原始作业可单独执行下列命令。

```bash
python3 -B decision/score.py --single h181-b1
```

如要核查简单规则及 H=181 的选择，应在新解包目录执行 `python3 -B decision/model.py`。它从对应 `../layout-decision` 文件读取独立先验以及用于同步分摊的 H=1 正式计时，重写相同的 `model-inputs.json` 和 `screen-H2-512.tsv`。请保留原封存文件，新的测量另取输出目录。

## 在原主机独立重测

真实生产源、四分片权重、数据和固定镜像在原沐曦主机。确认八卡仍分配给本实验且无进程，两个布局使用同一批卡，依次执行。脚本持设备锁、每次再检查空闲、检查事前门闩，并拒绝覆盖已有 tag。已有 tag 保留予复核。

```bash
cd /data/di-ps/overnight-20261202/layout-h
mx-smi
stamp=$(date -u +%Y%m%d%H%M%S)
for h in 64 181; do
  for shape in one8 two4; do
    tag="recheck-$h-$shape-$stamp"
    bash tools/run.sh "$tag" "$shape" "$h" || exit 1
    python3 -B tools/verify-run.py "$tag" || exit 1
    python3 -B decision/score.py --single "$tag" > "control/$tag.score.json" || exit 1
  done
done
```

`tools/prepare.py` 给每次作业设 `steps=3*H` 和 `stepsPerSync=H`，八卡定为 0–7，两四卡分开为 0–3/4–7，容器采用 `--network none`，所有角色只用本机环回。

## 模拟和配方来源

原生入口是 `/home/ailab/fzg/git/simulation/.venv/bin/python -B -m dips_sim plan|run`。要复核原生仿真，优先检查六项 `verification.json`、每个 Worker 的合成 step/profile 事件和各自的 PS 收据；H=2、181 位于 `emulator/jobs/`，H=64 位于 `emulator/h64/jobs/`。完整实际运行参数保存在相应的 `*.driver.json`。重新执行时拷贝相关 `inputs/`、`input-seal.json`、`run.py`、`parse.py` 到全新的输出目录，保持两布局依次使用 CPU 且避免与正在运行的 GPU 试验争用主存。以下例子使用冻结的 H=64 workload。

```bash
cd /data/di-ps/overnight-20261202/layout-h
target=$(mktemp -d /data/di-ps/overnight-20261202/layout-h64-emu.XXXXXX)
cp -r emulator/h64/inputs "$target/"
cp emulator/h64/input-seal.json emulator/h64/run.py emulator/h64/parse.py "$target/"
python3 -B "$target/run.py" h64-one8 h64-two4
python3 -B "$target/parse.py" h64-one8 h64-two4
```

配方普查以 `recipes/history-index.json` 和 `frequency.json` 的作业 ID 去重；已完成步数、PS 版本和监督 token 证据在 `selected-evidence.json`。旧作业的生产角色可能有不同的拓扑、数据和后端，它们提供 H 来源。此次真机结果只能对应所列配方、同机 PS 与八张 C500。

