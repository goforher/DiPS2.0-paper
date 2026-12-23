# 完整 MoE 核验进展（2026-12-11）

完整 Qwen3-30B-A3B-Base 权重下载、旧格式转换与独立逆校验通过。真实旧版加载函数的首个 shape 失败及单因素修复已验证。两版三步训练、三轮生产 PS 和第三步实际使用 v2 尚未完成；正文未修改。

| 本轮检查 | 实际结果 | 证据范围 |
|---|---|---|
| 固定 revision 的 25 个文件 | 全部下载并验证 | 16 个权重 shard；revision `1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9` |
| HF→旧 sequential 原生格式→独立逆变换 | 18,867 个 HF 张量、30,532,122,624 个参数逐值一致，全部有限 | 12,627 个 native tensors；完整逐张量记录已接回 Mac |
| 原 `251747b` 加载函数，目标几何和 FP32 schema 已配置 | FAIL：第一层 linear_proj 预期2048×2048，实际2048×4096 | 调用原 `common/initialize.py::load_model/check_state_dict`，读取完整122GB转换产物；并非启动PS服务 |
| 只修改 `common/config.py::get_param_shapes` 输出投影公式 | PASS：加载全部12,627张量、30,532,122,624参数，FP32 | `(hidden,hidden)`→`(hidden,head_dim*num_heads)`，+1/-1；未改专家导出、回装或协调逻辑 |
| 非零 router aux 的缩放 | 源码和代数检查通过 | 4个相关函数文本一致；DP2、M4、等监督token时，两边有效系数均0.000125；尚未动态验证 |
| 验收脚本 | 13个脚本语法通过；两侧都拒绝空观测 | 不是端到端测试通过 |

转换 checkpoint SHA256：`34a6d63e9c636b4f8638a8b6f2e39b52bdbd31166d88dda5c215ca4cd83fe89d`。

此处的 +1/-1 仅为本轮确认必要的 shape 修改，不包括转换器、目标配置、精度/优化器前提、启动器，绝不能当作旧版接入总成本。模型加载通过也不证明运行时绑定、前后向或生产通信正确。本轮使用新侧镜像的CPU PyTorch运行冻结旧函数，证明的是旧源码schema行为，不是旧生产镜像整体兼容性。

2026-12-11 17:59（北京时间）检查八张 C500 无设备进程；昨天的三平台任务容器已不在运行列表中。初次 SSH 被重置，关闭连接复用后恢复。此次未启动 GPU。正式上卡前须再次检查资源，完成两侧输入/配置冻结和实际镜像入口验证；不把当前瞬时空闲当作长期占用保证。

下一步仍是先运行旧版完整入口，记录 FP32 wrapper、厂商 GQA 等风险是否实际触发，再逐项最小修复；新版使用同一输入及可比配方完成相同验收。两个父版本已有 sequential MoE，本结果仍只能研究部署增量，不能代替首次建立家族支持成本。

## 证据与复跑

- `CONVERSION-EVIDENCE.json`：完整下载清单、运行回执、18,867条逐张量校验及转换清单。
- `SCHEMA-RECEIPT.json`：原始加载日志、失败 traceback、修改及复测结果。
- `SCHEMA-RESULT.json`、`attention-shape.patch`：便于核查的单项结果。
- `AUX-SCALING-REVIEW.json`：源码哈希、行号、条件及代数等价边界。
- `MISSING-EVIDENCE-NEGATIVE.json`：两侧空观测拒绝记录。

远端目录 `/data/di-ps/overnight-20261202/moe-full-pair-20261210/schema-check-20261211`；原入口 `tools/check_legacy_schema.py`。复跑需新输出编号，脚本有不覆盖旧结果的断言。原命令、镜像和完整源文件在此前CPU流程及本目录回执中保留；未切分支或修改原仓库。
