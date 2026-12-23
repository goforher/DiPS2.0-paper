# NSDI 2027 LaTeX 稿件

稿件由上一级 `paper.docx` 转为 LaTeX，沿用原题和 NSDI Operational Systems Track 版式。摘要和引言围绕参数导出时的旧权重与八卡分组决策展开。引言交代了前作部署、单机留存档案和本文受控实验各自的范围。

## 使用

- 主文件：`main.tex`。
- 第 2 节 `sec:decoupling` 记录参数交接故障、接口修改和数值对照。第 3 节 `sec:deployment-planning` 记录八卡分组、异步 Worker 的实际贡献和双 PS 分片放置的真机结果，并对照 CPU 回放。第 4 节保留 PS 共享和训练质量的待测问题。
- `references.bib` 和 `main.bbl` 收录正文使用的四条文献。
- 总览图：`figures/di-ps-framework-simple.pdf`，由同名原始 PDF 无损复制，按矢量图嵌入。
- 解耦架构图：`figures/decoupled-architecture.pdf`，在第 2 节跨双栏嵌入；同目录提供可编辑 SVG、144 dpi PNG 和生成脚本 `draw_decoupled_architecture.py`。
- 编译结果：`main.pdf`。
- 官方样式：`usenix2019_v3.sty`，未经修改；`template/` 留存官方示例源文件。

使用 Overleaf 时上传本目录的 `.tex`、`.bib`、`.sty` 文件及 `figures/`，将 `main.tex` 设为主文件，选择 pdfLaTeX 编译。GitHub 可直接管理这些源文件。

本地编译任选一种方式：

```sh
latexmk -pdf main.tex
```

```sh
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

```sh
tectonic main.tex
```

源码包含 XeTeX/Tectonic 兼容设置：跳过旧的 `breakurl` 包，改用 `hyperref` 与 `xurl` 提供原生 PDF 链接和网址换行，并关闭仅 pdfTeX 支持的可选 microtype spacing/kerning 功能；官方样式文件及版心尺寸保持原样。pdfLaTeX 下保持模板原有的 microtype 设置，因引擎不同可能出现细微换行差异。

## 转换说明

采用 NSDI 2027 征稿页指定的 USENIX 通用模板。格式为 US Letter、双栏、10 pt 字体、12 pt 行距、7 × 9 英寸正文区和 0.33 英寸栏间距；保留审稿版页码。

转换时的修订文本没有作者、机构或摘要。本稿保留匿名作者栏和 Operational Systems Track 标记，摘要按现有实测结果撰写。

总览图使用原始矢量 PDF，以 `figure*` 跨双栏排版并保留 `fig:platform-overview` 标签。旧 `platform-overview.png` 是历史素材。

2026-12-09 修订将首次接入和工程投入的估算改为已验证的 checkpoint 部署修改范围。2026-12-10 的部署验证补入了固定窗口的贡献计数及物理分片放置对照，逐组结果见[真机测量记录](../dips-overnight/deployment-hardware-20261210/README.md)。资源池容量和训练质量指标仍待测量。尚待清点的整个平台覆盖范围和原有汇总指标在 LaTeX 注释中保留字段名。

正文首次定义 Worker 为执行本地训练并与 PS 交换参数的一组设备，后续统一使用 Worker/Workers 和 Worker--PS。model adapter、training backend、hardware provider 分别指模型描述、训练状态管理和平台机制。第 2 节解耦结论基于 `../dips-overnight/QWEN25-PAIR.md`、`REGRESSION.md`、`PLATFORM-AUDIT.md` 等既有证据。

## 解耦架构图

Figure 2 并排比较 Legacy integration 与 Refactored integration。两侧保留相同的 Worker 协调、PS 全局更新和外部厂商执行栈；同一种浅色标出模型、后端、平台的适配职责。旧侧以已审计的沐曦部署为例，展示 Worker/PS 重复的模型几何设置、启动器平台参数和后端训练补丁。新侧突出三个设计结果：Model adapter / Shared description、Backend interface / Explicit handoff、Hardware provider / Replaceable services，并显示交换从 native tensors 转为 canonical tensors。图中使用直角框和短标签，双向实线表示参数交互，无箭头虚线表示依赖；框表示逻辑职责，不是进程部署。

图不把旧侧已完成的 Qwen2.5 对照标成仍有 stale uploads：其通用 gather 修复已单列为前提。图也不宣称支持任意硬件、无需核心修改或消除了厂商依赖。Master、镜像准入及具体 gather/master-weight 操作保留在正文讨论，图的旧侧不泛化为所有历史 Di-PS 部署。模型部署的文件与行数继续由表 1 报告。

架构关系核对依据为 `../dips-overnight/C500-PROVIDER.md`、`PLATFORM-AUDIT.md`、`QWEN25-LAYOUT.md`、`QWEN25-PAIR.md` 和 `REGRESSION.md`。本次未访问训练机器或运行新实验。

重建矢量文件（需要 ReportLab）：

```sh
python3 figures/draw_decoupled_architecture.py
pdftoppm -singlefile -r 144 -png figures/decoupled-architecture.pdf figures/decoupled-architecture
```

生成脚本优先使用 macOS Arial，并将字体嵌入 PDF；其他系统回退到 ReportLab 自带 Vera。SVG 保留文本、形状与连线，便于继续编辑。当前本机可用 Python 为 `/Users/xile/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3`。

## 解耦量化证据

表 1 记录部署同一 Qwen2.5-7B-Instruct checkpoint 的目标专属改动：旧版 PS 几何与 Worker 启动设置合计 2 个文件、+16/-10 行，新版本机镜像模型准入为 1 个文件、+1/-1 行。表中另列增删总量 26 vs 2，以及目标专属模型/PS 算法修改 0 vs 0。line edits 定义为新增与删除行数之和，一行替换记作一增一删；不等于不同源代码行的数量。两端已有模型家族与算法支持；这些是实际采用的部署补丁，不是首次支持新家族的完整成本或工时。计数排除 checkpoint 准备、实验包装和观测代码，并将旧版通用 gather 修复单列为前提。正文另报告 `a0964cf → 75c22b4` 中补齐 Qwen2 projection bias 的一个 adapter、+7/-3（10 行生产代码增删）；这一步复用了更早的公共 bias 绑定，不能当作全部家族支持成本。

可在工作区根目录复算部署表：

```sh
git apply --numstat dips-overnight/qwen25-patches/old-geometry.patch
git apply --numstat dips-overnight/qwen25-patches/old-launcher.patch
git apply --numstat dips-overnight/qwen25-patches/new-local-profile.patch
```

配对验收与限制见 `../dips-overnight/QWEN25-PAIR.md`；家族支持历史的完整计数见 `../dips-overnight/qwen25-pair-evidence.tar.gz` 中的 `compare/family-history.json`。硬件仍无接口形成前后首次接入同等实体平台的公平配对，因此没有填写硬件工作量降幅，也没有将公共 provider 抽取的总 diff 当作单次接入成本。

## 官方来源

- [NSDI 2027 Call for Papers](https://www.usenix.org/conference/nsdi27/call-for-papers)
- [USENIX Conference Paper Templates](https://www.usenix.org/conferences/author-resources/paper-templates)
- [官方样式文件](https://files.usenix.org/s3fs-public/usenix2019_v3.sty)
- [官方示例源文件](https://files.usenix.org/s3fs-public/usenix2019_v3.2.tex)

模板获取日期：2026-12-01。

## 已完成的检查

当前版本已用 Tectonic 编译为 7 页 PDF 并逐页检查。摘要和引言在第 1 页，两幅图在第 2、3 页，部署规划位于第 3–6 页。表 3 保留五个同步间隔的预测值、硬件实测中位数及预先设定的波动判据。表 4 报告两个平台的异步发布速率，以及第二个 Worker 在固定观察窗内的发布量和计算量。第 6 页另列沐曦超时后重跑与双 PS 放置结果。

本次编译使用临时依赖缓存：`TECTONIC_CACHE_DIR=/private/tmp/dips-paper-tectonic-cache tectonic --keep-logs main.tex`。首次下载依赖后，同一缓存可以供后续本地编译复用。
