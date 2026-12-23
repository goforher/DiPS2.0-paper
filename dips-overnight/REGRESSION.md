# 回放首轮导出回归

在沐曦的原始目录执行下面命令，或在解开本次证据包的目录内执行相同的 Python 命令。读数回放只需 Python 3 标准库和包内观测文件；扫描完整 FP32 快照需使用沐曦原始目录和已固定的 CPU 镜像。

```bash
cd /data/di-ps/overnight-20261202
python3 -B owner-probe/regression.py
python3 -B owner-probe/check_negatives.py legacy-runs/probe-on
python3 -B trace-followup/export_stages.py
```

预期三方对照整体退出 0。其内部以 `--require-coherent-upload` 分别校验每次实收元素与 optimizer 所有者的新值，原开启组单独运行退出 1、关闭组和导出前等待组均为 0。聚合检查同时要求原开启组仅在预选的四个异常点违反这一条，源值、线缆、PS 重放、回读和第二步 forward 的其余检查均通过。两个故意破坏的输入（改一个 BF16 ULP、删除一条 PS 实收）都必须退出非零。

完整模型按版本先核对快照槽记录的 base 版本，再对 291 个张量的 FP32 位模式逐元素比较。8B 快照只保存在沐曦。复查相同数据用以下命令。

```bash
cd /data/di-ps/overnight-20261202
bash trace-followup/whole-model/recheck_all.sh
bash trace-followup/whole-model/run.sh r1 r2-no-param-gather --versions 1 --expect-first 741881641
```

如需重新训练，请先确认本机 0–7 号 C500 都空闲，使用新运行 ID，依次启动以下三组。封装也会在占卡前检查 `mx-smi` 和输出目录。三组各三步、一个八卡 Worker、本机回环 Master/PS。权重与数据沿用同一只读资产，读取实收 PS 原值的观察器只在首轮采样。

```bash
cd /data/di-ps/overnight-20261202
bash owner-probe/start-group.sh on probe-recheck-on
bash owner-probe/start-group.sh off probe-recheck-off
bash owner-probe/start-group.sh fence probe-recheck-fence
python3 -B owner-probe/verify_chain.py legacy-runs/probe-recheck-fence --mode fence --require-coherent-upload --out /tmp/dips-fence-recheck.json
bash trace-followup/whole-model/recheck_all.sh probe-recheck-on probe-recheck-off probe-recheck-fence
```

`owner-probe/export-fence-production.patch` 为独立的生产源码改动，只用于冻结的 dlhetero 工作树。`owner-probe/export-fence-traced.patch` 是在同一观测框架中引入此次改动的差异。三组运行分别保存 `worker-coordinate-rank*.jsonl`、`ps-coordinate-trace.jsonl`、实际配置和运行退出码。
