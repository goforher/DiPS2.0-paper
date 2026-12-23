# 沐曦单机复核

原始实验根为 `/data/di-ps/overnight-20261202/layout-profile`。只在 `ailab@10.201.6.9` 运行设备和全尺寸 CPU 作业，输入和镜像位置写在 tools/container.sh。设备集合为 C500 0–7。

## 原始证据重算

解包的根目录保留 layout-profile 和相邻历史输入。先检查 SHA，再进入 layout-profile 解析已完成正式作业。

```bash
tar -xzf layout-profile-evidence.tar.gz
sha256sum -c SHA256SUMS
sha256sum -c layout-profile/decision/INPUTS.sha256
cd layout-profile
sha256sum -c decision/seal.sha256
python3 -B decision/score.py
python3 -B decision/report.py
python3 -B decision/verify-evidence.py
```

独立原始与审计作业以 prior- 前缀存放，每项各三次同步。每rank的 steps、syncs、transfers 在 runs/worker1/training/rank-*.json，边界事件文件及其位置见 TIMING-METHOD.md。共同 profile 和对应H向量在 profiles/，两方法对同一文件的读取哈希见 emulator/。

## 新标签重跑

先确认八卡仍获分配且空闲。每项作业前工具会再次检查设备，持有设备锁，拒绝复写既有作业。正式点在 decision/order.tsv，重新执行时必须使用新的tag，记录实际重跑差别。

```bash
cd /data/di-ps/overnight-20261202/layout-profile
mx-smi
stamp=$(date -u +%Y%m%d%H%M%S)
while read -r oldtag layout h; do
  tag="recheck-$oldtag-$stamp"
  bash tools/run.sh "$tag" "$layout" "$h" || exit 1
  python3 -B tools/verify-run.py "$tag" || exit 1
  python3 -B decision/score.py --single "$tag" > "control/$tag.score.json" || exit 1
done < decision/order.tsv
```

Emulator 的完整运行命令保存为 emulator/jobs/*.driver.json，源码入口是 simulation/.venv/bin/python -B -m dips_sim run。使用新输出目录重放冻结的每H workload，保持 CPU 作业与 GPU训练依次执行。原有输入、profile、参数和预测均可用其清单核验。


verify-evidence.py 会独立重建共同 profile 并逐字节比较，重算旧/新分摊及原生预测收据，比较两套原始正式记录解析器，并验证 score/report 的确定性。此步骤不启动 GPU、模型或新的 PS。封存摘要位于 decision/seal.sha256；打包全部文件另由包根 SHA256SUMS 校验。旧 H1 校准和 H64/181 诊断的紧凑输入随相邻目录一并归档。
