# r4 昆仑容器中断诊断

采集日期：2026-12-10；下表时间均为北京时间（UTC+8）。只读审计，没有更改训练、驱动或超时配置。

**终止路径已有直接证据：14:41:19 有一个独立 sudo 会话执行了针对 r4 昆仑容器的 `docker stop --time 25`，早于 14:41:48 开始的设备 broadcast timeout 和 14:42:00 容器退出。不能把这些后续 kernel timeout 当作训练原发故障。** 尚未确定该停止操作的业务原因，不推断操作者身份或意图。

| 北京时间 | 直接观测 | 证据 |
|---|---|---|
| 14:41:19 | sudo PID 683260 查询 r4 容器 ID；PID 683296 执行 `docker --host unix:///var/run/docker.sock stop --time 25 q32-three-20261210-r4-kunlun` | `kunlun-stop-audit.txt` |
| 14:41:19 起 | 该 sudo 命令属于 UID 1001、audit/systemd session 83394；完整命令行保留 | `kunlun-stop-session.txt` |
| 14:41:48 | 首个选定时间窗内的设备错误：kl3_dev5 / PID 550373 / `kl3_broadcast_Entry` / `reason[29] task timeout` | `kunlun-kernel-order.txt`，查询窗 14:30:00–14:42:10 |
| 14:41:51–14:42:00 | 其他设备同类 broadcast timeout 与 `KL_XID_KERNEL_EXCEPTION`，PID 550370、550372、550374、550376、550371、550377 | `kunlun-kernel-order.txt` |
| 14:42:00.287909 | 容器退出 137，`OOMKilled=false` | `kunlun-watchdog-and-state.txt`；Docker 原始时间为 06:42:00.287909256Z |
| 15:00 以后审计时 | 原 r4 host watchdog PID 536570 仍在休眠；等待至 16:32:16，随后才对精确容器 ID执行 `stop --time 30` | `kunlun-watchdog-and-state.txt` 与 `r4-watchdog-source.txt` |

## 归因边界

- Docker 停止命令先于设备异常约 29 秒。此时序支持“容器被停止，设备 collective 随后报错”这一终止路径；不支持“原发 XPU kernel 错误先导致容器 137”。没有据此修改驱动、collective timeout 或训练代码。
- 原 watchdog 的目标是精确容器 ID `5e8e3bb98c2619c94ba21bf34b061b8213e4b6a881b8d4c156173533cda1ec9c`，截止参数 `1796891536.1026607`（16:32:16），命令为 `--time 30`；实际先行停止使用容器名、`--host unix:///var/run/docker.sock` 和 `--time 25`。原 watchdog 当时尚在休眠，日志为空。
- `BUDGET.json` 的原始总截止为 `1796891596.1026607`（16:33:16）。调度器 `wait_roles` 在其前 120 秒才做预算停止；14:42 中断早于预算。两机在 15:00 的 UTC 时间一致，没有发现当时的时钟偏差。
- Docker 配置显示容器入口为 `bash -c 'sleep infinity'`，`HostConfig.Memory=0`；`OOMKilled=false` 和选定 kernel 时间窗未命中 OOM 记录本身不能证明从未发生过任何内存压力，但已有先行 stop 的直接证据，无需用 OOM 推测解释这次退出。
- r4 留存 `resources.jsonl` 记录上述 PID 为 `/opt/di-ps-venv/bin/python` 的训练卡进程。`r4-pid-match.json` 提取了 66 个匹配采样的首末样本；最后一个为原始文件第 77 行、14:41:24.589834，Worker3 状态为 localStep=32、version=1、WAITING_PS。这是与该作业资源观测的 PID 匹配；不将设备异常归于之后建立的新容器。
- 15:00 的即时 `xpu-smi` 检查为 0–7 卡全部 0 MiB、0%，无运行卡进程。此瞬时空闲不承诺其他作业以后不会占卡；r5 启动前应另做资源核验。

## 复核与文件

`collect.py` 保存精确只读 SSH 命令，通过沐曦跳板读取昆仑。运行 `python3 collect.py` 可再次导出历史日志和当前 watchdog 状态；动态状态会变化，重新运行会覆盖同名导出，原始证据请先保留。

`COLLECTION.json` 记录每个导出文件的目标节点、命令、返回码、字节数和 SHA-256。`python3 summarize.py` 可离线重算 PID 交叉核对与全目录 `SHA256SUMS`。哈希清单不包含自身；后续重新采集或编辑报告后应重新计算哈希。

本诊断不改变先前全局同步证据：r4 三 Worker 已完成首轮发布/回读并用 v1 继续训练；第二轮等待期间发生上述停止。r5 的稳定性结论须由新的连续同步观测独立建立。
