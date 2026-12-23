# PS CPU 内核诊断：采集与复算

只在沐曦 ailab@10.201.6.9 使用CPU。下列完整重放不是历史训练输入复现，而是相同339张量形状、7,615,616,512元素的合成负载。每次两个逻辑Worker各四个CPU传输owner，连续三轮；全部通信均在无外部网络的容器loopback中，没有Master或GPU。

## 本轮冻结与入口

实验根：/data/di-ps/overnight-20261202/ps-kernel-diag。
生产源快照：../layout-decision/source-bd4c787/src，commit bd4c787c18240215ad84a7c34615bc1ec734442f。
生成器：simulation commit 73a811dcf6128737bb45677b68f3b3aa585ba080。
生产镜像：sha256:912c1213ff84d82807907cf82690e6eef9ffdee1e2303c15bfeb3b6081d3f53d。
运行环境是Python3.10、Torch2.4.0+metax3.0.0.3、NumPy1.26.4。没有启动替代栈。

本轮启动前生成 decision/TOOLS-FROZEN.sha256，涵盖原设置的29份工具/计划/验证材料。两个诊断作业的受控启动是：

```bash
ssh ailab@10.201.6.9
cd /data/di-ps/overnight-20261202/ps-kernel-diag
sha256sum -c decision/TOOLS-FROZEN.sha256
python3 -B decision/run_controlled.py diag-b1
python3 -B decision/run_controlled.py diag-b2
```

原标签已存在时会拒绝覆盖。未来另获预算进行复跑时，先核对本机CPU/内存及并行任务，再以新标签运行 `bash tools/run-replay.sh full 2 fresh-diag-label`。本轮不会用该入口自动扩大两次诊断预算；第三次单因素验证如执行，另有在先计划和独立工具冻结。权限/采集器与小数组纯函数探针没有构造PS，不属于三轮PS作业。

CPU亲和0–159、内存节点0–1；OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1，MKL未设；normThreads/normWorkers=12。保留默认NUMA/THP，不更改内核安全策略。镜像普通UID1001，--network none，无设备挂载和新增capability。run-replay.sh逐项记录真实镜像、CPU/内存许可集合、解释器和源文件SHA。

## 输入与数值验收

seed42、周期257，初始FP32值为((全局偏移+42)%257−128)/1024；初始动量0。两候选分别减.001/.002并BF16 RNE，固定prepared候选每轮完整重传；PS的FP32参数和动量连续演化。两贡献权重各.5，Nesterov lr=.8、momentum=.9、clip=1。沿用生产逐张量FP32范数契约和NumPy聚合/upload-reuse。manifest H128仅作贡献预算标签，没有训练步骤或计算等待。

必须同时看到 complete.json、原oracle.json和diagnostic-regression.json通过。原oracle源码与原容差未改；检查四版真实全量FP32主权重/动量SHA、32份实际BF16接收摘要及三轮clip，再与此前三次生产基线逐位对比。协议帧哈希仍计入传输；额外整版SHA放在请求窗外，页面触碰效应保留。oracle只在PS和clients退出后执行。

## 计时、原生栈与扰动

粗边界保存monotonic_ns、process_time_ns、thread_time_ns及相邻RUSAGE_SELF/RUSAGE_THREAD的user/system、minor/major faults、两类context switches、Linux累计maxRSS。调用依次读取，不是同一瞬间的原子快照；getrusage微秒粒度以ns存储，不因此获得纳秒精度。process CPU包括整个PS线程组，thread只包含实际norm调用TID；任何重叠进程CPU区间不相加。

norm_observer从冻结原函数AST插入标记，机械移除观测调用后恢复原AST；新增代码、差异、原始AST摘要及创建/释放顺序纯函数自检随包附带。4077个标记覆盖2×339个张量，分隔subtract RHS、赋值重绑定、Torch view/norm、候选归约与函数退出。差分RHS仍包含创建输出、写入和运算；重绑定残差也含边界开销，不能分别冒称纯malloc/free。探针可见开销单列，已嵌在服务时间内，不能再加一次或机械扣除。

仅PS子进程由镜像自带py-spy0.4.1以5Hz native+threads/chrometrace采样，未加idle或nonblocking。默认会短暂停止目标；Chrome B/E为压缩栈转场，不是独立样本计数或累计CPU秒。父/子PID、Python线程ident/native TID和启动时钟分开保存；相对时间原点存在显式误差区间。采样器自身CPU/RSS与1Hz采集器CPU/RSS另列，其用量低也不能证明目标没有受到干扰。

perf_event_open及内核/proc stack读取被当前默认权限拒绝；保存errno，不改权限。没有内核调用栈。wchan或整机计数只作旁证。preflight/PREFLIGHT.md有两处文字勘误，修订副本及diff独立保留；执行工具和29项冻结摘要未变。

## 标准库离线复算

解包后以临时输出目录运行；不启动PS、模型、网络或GPU。源码与输入在包内，生产镜像与厂商运行库仍须由原主机提供，轻量离线复算不需要它们。

```bash
python3 -I -S -B decision/verify_bundle.py --root .
```

各分项入口为audit/recompute_timing.py（旧归属）、audit/recompute_rounds.py（逐轮闭合对账）、audit/regression.py（已存完整数值收据与257类独立重算）和analysis/native_resources.py（进程/TID/原生栈/采样边界）。完整执行命令和最终验收收据在统一入口内。轻量复核不声称再次扫描已释放的大数组；真实完整扫描的SHA在运行时原oracle和state/客户端收据中。

交付副本仅去掉fixture临时localhost认证token，所有数值字段保留，原字节SHA及脱敏说明记在REDACTIONS.json；最终SHA256SUMS校验交付文件自己的字节。旧证据包未改，旧归属审计所依赖的原始五个作业选集另复制到historical/ps-service-audit。

## 唯一第三次定向验证

两次原设置完整验收通过后，于2026-12-03 03:03:51 UTC（北京时间11:03:51）启动scratch-c1。decision/SCRATCH-BEFORE-RUN.md及23份候选材料已在02:58:15 UTC冻结，SHA清单为decision/SCRATCH-FROZEN.sha256。入口为 `python3 -B decision/run_scratch_controlled.py`；只允许此固定新标签并检查两次先验退出/数值通过。预算到此停止。

实际launcher为tools-reuse/run-replay.sh，仍挂载原tools，只覆盖norm_observer、其身份目录与launcher自身，另只读挂载原观测器。冻结原生产源码、整个PS、客户端、oracle、collector、采样设置均保持不变。候选仅在每次norm内创建最大张量长度scratch并指定subtract的out，首次触页和最终释放都包含在范数窗。数学diff与机械恢复原AST证据位于tools-reuse/norm-observer-source/；不能把该实验副本称为已部署到生产仓库的修改。
