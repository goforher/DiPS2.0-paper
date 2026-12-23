# 本机有哪些完整权重可用于比较一次新模型接入

2026-12-02。仅通过 10.201.6.9 读取本机文件及已有容器镜像。CPU 离线探针使用只读、禁网、无 GPU 的临时容器。未修改原仓或启动训练。历史三机材料来自沐曦磁盘上的原始 JSON，不联系另外两台服务器。

**首选将 Qwen2.5-7B-Instruct 作为补做旧版接入的真实目标。** 本机有完整权重、真实偏置差异以及新版首次适配与后续修复的父子提交。两次提交之间还能观察公共 Megatron 能力形成。旧 Worker 外部 Megatron 已有 Qwen2.5 转换器，独立逐值互读覆盖全部 339 个 HF 张量（见 QWEN25-LAYOUT.md）。旧版冻结 PS 已经能表达对应 fused QKV bias，但没有目标选择项，未找到旧版同目标实际新增提交与完整训练证据。现有材料可以衡量新版发生过的修改，无法计算旧→新同功能接入的成本比。

## 什么算通过

将同一分片、配置、分词器标识为固定输入；原始张量的名称、形状、dtype 及数值须按正确的分组顺序映射到本地 Megatron，真正开始训练，并完成两次 PS 聚合。若验收还要求从 v2 继续训练，须单列第一个使用 v2 的本地步骤。本次独立实验做到在两份冻结代码上调用原函数检验名称和形状，并将本机分片逐字节与新侧历史运行相连。之后的运行证据来自存档。

| 候选、本机完整性 | 重构版本的实测门槛 | 旧版及能否配对 |
|---|---|---|
| Qwen2.5-7B-Instruct，4/4 分片、339 键、7,615,616,512 个 BF16，配置/分词器/全分片 SHA 与历史实跑一致 | 999097f 不认识 qwen2；0113c4c、a0964cf 均只列 255 项，遗漏 84 个实际 bias；75c22b4 起 339/339；bd4c787 官方 inspect 为 ready。历史 16 rank、每 rank 4 步、两次 PS 聚合 | 旧 PS 1c9eebb 工作树的 5 种入选项无 Qwen2.5。原始 HF 键 / 原生键配现有几何均失败；提供候选几何，原 PS 函数接受 199 个映射形状。旧 converter 与新版绑定已全量逐位互验，缺旧 Worker+PS 的实际加载、训练及往返。最适合补做相同目标的有界工作。 |
| GLM-4-9B-0414，4/4、523 键、9,400,279,040 个 BF16；全分片/配置/分词器与历史实跑一致 | b04dcf2 不认识 glm4；b25056c、5dae97c 的 expected 483 中 80 项实际不存在，又有 120 项实际权重未声明；5410a88 为 523/523、bd4c787 ready。历史 16 rank、4 步、两轮 | 旧冻结选择项无 GLM。真实 checkpoint 有每层两处额外 norm，旧后端前向及转换的实际改动未测。适合作为扩展公共接口的反例。 |
| GLM-4-9B-Chat，原始 10/10、284 BF16 键；canonical 派生本 1/1、283 BF16 键，少 32 个元素 | 原始 chatglm 在 bd4c787 为 config-invalid；派生本为 ready。原始 tokenizer.model 有 2,623,634 字节，派生目录的 tokenizer.json 仅 3 字节。0414 的架构是 glm4，另有 523 键 | 只接受转换后的输入与旧版双方新增为两种问题；不能借用 0414 的运行作为 Chat 的验收。 |
| 原始 Qwen3-Next-80B，41/41、75,944 BF16 键，162,649,725,440 字节净载荷 | bd4c787、MetaX/Megatron、TP1/PP1 官方 inspect 为 backend-unsupported，明确给出 BF16 CPU offload 资格上限 64M，完整 80B 未准入 | Next 与旧提交 b2406ee 新增的 QWEN_3_30B_A3B / QWEN_3_235B_A22B 是不同结构。只在已查可读目录内，没找到这两个 MoE 或 Llama3-8B 的完整原始 HF checkpoint。8 卡没有这几个目标的等价可训练证据。 |
| 27B 多模态、Pythia | 原始 Qwen3.6-27B、标作 Qwen3.8 的 raw 都 1,199 键，分别 15/18 分片；原始 qwen3_5 包装在 bd4c787 为 adapter-missing。另有文字子模型/导出件。原始 Pythia 有 94 张量，含 U8 buffer；原始 GPTNeoXForCausalLM 同样 adapter-missing | 缺两侧相同功能及提交。其缩小、转换或裁剪版本不能代替原始目标。 |

## 真实 Qwen2.5 差异落在何处

实物目录为 /data/di-ps/models/Qwen2.5-7B-Instruct。28 层、hidden 3584、28 个 Q 头/4 个 KV 头、每头 128、FFN 18944、词表 152064。每层 q_proj.bias 为 [3584]、k_proj.bias 与 v_proj.bias 各为 [512]，没有 q_norm/k_norm。config、tokenizer.json、tokenizer_config、vocab、merges 均在；本权重目录没有 README。模型锁为 sha256:2f159060b351ac724442e5477ef30fff2b18ec69ad2912ea46e6fe4ead82fa70。它锁定实跑使用的字节，历史 model-input.json 的上游身份字段标注为 operator-supplied labels。/home/ailab/models/qwen3b 有 README 和 434 项索引，实际 0/2 分片，不能冒充第二套完整 Qwen2.5。

- Di-PS-Distribute-3nodes 的 999097f→0113c4c 真实变更为 src/di_ps/models/adapters/qwen2.py +177、registry.py +9/-3，另有 fixture +22、三项测试 +135/-4。Qwen2Architecture.parameter_shapes（0113c4c:64）和 validate 的 bias 假设（:104）被真实 339 键推翻。这个提交只证明添加家族与测试，不能单独计为支持真实 7B 的完工成本。
- 同仓 a0964cf→75c22b4 为 qwen2.py +7/-3、test_qwen2_adapter.py +7/-5。Qwen2Architecture.parameter_shapes（75c22b4:70）补齐三偏置，随后向后端声明 qkvBias=True（:177）。修复本身没有改 Worker、PS 或 Megatron 实现。两个指定边的生产变更机械合计 +193/-6，但中间另有 071e13a、6ba8497、879bd64、b04dcf2 重写公共组织，b04dcf2→b25056c 为 GLM 在 Megatron bindings/decoder.py 增加 +12 行并更改 builders/decoder 等文件；不能归给 Qwen2.5，也不能说原接口从一开始就已支付真实 bias 的所有支持成本。完整逐文件统计在 new-history.txt。
- 旧 dlhetero 部署快照 .git 主分支 1c9eebbf568c517acb11235a576cefbd9c651252。3dps/param_server/common/config.py:10、39、164、203（get_param_shapes）已注册通用 self_attention.linear_qkv.bias；initialize.py:15 的 load_model 使用 Megatron .pt，:47 的 check_state_dict 验原生键和形状。对实际 339 个 HF 张量的形状执行独立映射，得到 199 个旧原生形状，元素总和相同；旧默认 Qwen3_8B 的 embedding 期待 (151936,4096)，现实为 (152064,3584)，断言失败。仅向未修改的 get_param_shapes 传入 Qwen2.5 几何，即可让 check_state_dict 接受这 199 项（含 [4608] fused bias）。该形状探针使用 torch.empty(device='meta')。后续 QWEN25-LAYOUT.md 已独立验证外部旧 converter 的真实 GQA/FC1 排列，尚未执行完整转换 CLI、Worker/PS 加载与往返。旧校验函数只遍历所给 state 中的键；探针另断言全部 339 原键都被消费，不能把它当独立数值 oracle。
- 旧仓镜像可见 refs 的 3dps 目标关键词检索和配置历史均未命中 Qwen2/GLM；旧 cfe9ad0→df6d0ac 明确新增另一目标 Qwen3-8B，251747b→b2406ee 新增另两种 Qwen3 MoE；不要将这些行数和 Qwen2.5 对减。两个镜像分别为旧 PS 47ba4f7a97dd 和 Worker eeaa671ffdb9；PS 部署文件 SHA 见 old-ps-source.txt，Git refs 与提交见 old-target-search.txt、old-history.txt。

## GLM 在接口形成后的反例

0414 实物有 40 层、hidden 4096、32Q/2KV、partial_rotary_factor=0.5；每层一个合并 gate_up_proj.weight，另有 post_self_attn_layernorm 和 post_mlp_layernorm。5dae97c→5410a88 改适配器 glm4.py +17/-9，在 Glm4Architecture.parameter_shapes（:72、141、147）描述真实权重。公共 adapters/api.py +8、decoder_layout.py +1，Megatron 新增 sandwich.py +104（SandwichTransformerLayer:23 的前向 :82 执行新 norm），并改 bindings、builders、decoder、inspect 及新增或扩充测试。这次确实越过适配器边界。b25056c→5410a88 不是一个单独父子边，不能以其总 diff 计算。GLM 比 Qwen2.5 更适合解释“何时必须扩接口”，其旧端代价及端到端等价仍待实作。

## 运行证据和覆盖边界

历史目录是三机仓 artifacts/verification/megatron-platforms 下 qwen25-7b-real-3node-20261021-1635、glm4-9b-0414-real-3node-20261021-1940。两个 model-input.json.weightLock 都对得上本机全数 4 个完整分片、配置与 tokenizer；verification.json 记录每组 8 个 MetaX rank 和 8 个 Ascend rank、各节点 TP2/PP4/DP1，均实例化原生 GPTModel。每 rank 四步 baseVersion=[0,0,1,1]；PS 原始 collected/runs/ps0/result.json 有两次各 2 Worker 的贡献、发布 v1/v2，每次分别覆盖 339 或 523 个完整参数键。两个 verifier 记录 canonical 分片、同布局 shard digest、按 token 权重检查通过。证据没有 v2 后再训练的步骤，未提供两版数值一致与 HF loss oracle。该运行的 16-rank 异构拓扑不能直接作为单机 8 卡的容量或同功能成本证明。没有对外部模型站点进行在线身份认证。
 
119 个可读候选目录中，61 个通过全部 safetensors 文件头/分片内连续范围/大小、索引路由及索引声明字节数（如有）的校验；25 个缺片或索引不全，32 个无 safetensors/index，1 个 prefetch 未通过校验。61 包含转换件、同源快照和 tiny fixture。检索限于本机可读的 /home/ailab、/data/di-ps、/data/di-ps-assets、/data/mxcpl、/data/gx_workspace、/data/internlm2_5-20b 及 /datapool 的资产，限本地文件系统，未遍历第三方私有目录、NFS、容器系统层；未识别的 .pt 快照与未授权目录均不能用来证明全机不存在某模型。主候选八个分片另外做了全文件 SHA；其余全量模型仅检头和索引。路径名含 old-init、converted、canonical、tiny、训练快照的件没有当作新增模型数。

复核入口：inventory.json 逐目录列 shard、键总数、dtype、tokenizer/config SHA 和异常；layouts/*.json.gz 逐键列 shard/dtype/shape。primary-payload-sha256.txt 和 historic-evidence.json 对应完整分片、原始运行 JSON SHA、逐 rank 进度、PS 回执。headers.py、stock_shape.py、legacy_shape.py、link_historical.py 是本轮审计脚本；probe-src/ 由相应 git archive 提取，stock-<rev>.json、legacy-qwen25.json 是直接调用输出。生产源码未修改。最值得补的单项是以该 Qwen2.5 权重为共同输入，从冻结旧版实际新增目标并保留补丁，在同一台机器与新版均通过相同的逐权重逆映射、连续三步/两次 PS 并训练使用 v2 的验收，再逐文件比较接入差异。

补充逐位验证及旧 Worker 模型配置范围见同目录 QWEN25-LAYOUT.md。完整双向逐位输出在 layout-values.json。
