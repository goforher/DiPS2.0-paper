# Qwen2.5-7B 的旧转换器与新版绑定能否逐位互读

**可以，已覆盖全部 7,615,616,512 个 BF16 元素。** 对本机四个真实分片，旧 Worker 所带上游 Megatron 转换器打包的 199 个原生张量，由新版生产绑定解出，与原始 339 个 HF 张量逐位相同。反向将同一份 HF 输入通过新版生产绑定写入新分配的原生缓冲区，也与旧转换器结果逐位相同。该试验覆盖了整个本地 TP1 权重布局，没有实例化 GPU 模型、运行转换 CLI 或经过 PS 服务。

## 两套独立生产代码

- 旧 Worker 镜像 eeaa671ffdb99f18eab8f86899076b31f9575e63f5b80a1b5cbf8fa5984d2370 的 /root/workspace/Megatron-LM-3dps 位于 46db178e57ce5d48581c70ec197b1686ec234516；其 tools/checkpoint/loader_llama_mistral.py 的工作树和 HEAD 内容 SHA-256 均为 a124f45a626b01c1ff30bcc8e1e493d5ba1f1444b1f9c8c6dea42bb5ed2f550a。真正引入 Qwen2.5 转换的是该外部仓 0d89fc4c0d4394f915fffff11212d6957652337f→d28e26ed06b728d433dfef1ad602279ca510519a，loader +23/-5，saver_mcore +6/-2。git merge-base --is-ancestor 返回 0。不得计入旧 Di-PS 针对此型号的新增工作量。
- 旧 converter 的 add_arguments:22 支持 --model-size qwen2.5，:466–468 选择 HuggingFaceTokenizer、启用 add_qkv_bias。load_args_from_checkpoint:277 从原始 config 读出 28 层、3584 hidden、28Q/4KV、FFN 18944、词表 152064。set_attn_state:326 将每层 Q 视为 4 组，每组 896 行，K/V 各 128 行；在每个组内按 Q、K、V 顺序拼接（:342–352）。set_mlp_state:357–367 按 gate、up 拼入 FC1。set_layer_state:370、set_preprocess_state:313 和 set_postprocess_state:319 负责 norm、输入与输出。官方完整工具还有 AutoModelForCausalLM.from_pretrained:389、构建/初始化 Megatron 模型及 fused_kernels.load:517 等步骤，本试验仅隔离调用了上述真实赋值函数。
- 新 Di-PS-Distribute-3nodes bd4c787 的 src/di_ps/backends/megatron/bindings/__init__.py:133 native_bindings 从原始 config 选择 qwen2 adapter；_decoder_family:31 从模型事实取得 qkvBias。bindings/decoder.py:135–155 原生按组取 Q、K、V 权重和偏置，:190–193 把 FC1 分成 gate 与 up。验证调用该公开入口，没有自写反向排列。
- 另一个独立检查来自旧 Megatron 模型本体。megatron/core/transformer/attention.py:805–841 的 get_query_key_value_tensors 把 projection 的输出视为每组「Q 行 + K 行 + V 行」再按三段切开；:708 原生 projection 从 add_qkv_bias 选择真实 bias 参数。mlp.py 的 gated linear unit 对 FC1 结果按末维拆成两份。旧 dlhetero 的 3dps/param_server/client/megatron_send_recv.py:509、541、561 与 :750、774、793 则依赖公共原生形状表，并为多 TP 的 FC1 成对组装和拆分 gate/up。本次逐值验证的是 TP1；多 TP 的分组、收发仍须单独验证。

## 完整性与负对照

实验使用只读、无网络及无 GPU 的容器；从已哈希的模型目录逐层读取真实值；向旧 converter 的标准层属性提供 CPU 张量缓冲区，不产出任何大权重文件。因按层流式，新绑定通过 pp=28、pp_rank=层号来生成真实全局键名，不代表运行了 28 个 pipeline rank。每个原始键只消费一次且穷尽索引。每层沿两方向比较整张量的 int16 位图，保留 BF16 的每一位；顶层 embedding、lm_head 和最后 norm 均纳入。另为 28 层各做两次负对照：全 Q、全 K、全 V 直接串联的 bias 在 28/28 层被拒；交换 gate/up 也在 28/28 层被拒。整个探针没有修改生产源码。可机器核查 layout-values.json 的 tests 和 totals，各候选输入字节与历史权重锁在 historic-evidence.json，原始函数文件在 frozen_loader_llama_mistral.py。

复现：在沐曦执行 bash /data/di-ps/overnight-20261202/trace-followup/checkpoints/replay-layout.sh。该启动器以固定现代镜像载入自旧镜像逐字复制且与旧 Git HEAD SHA 一致的 Python 文件，和从新仓 bd4c787 git archive 提取的模块。只读 CPU tensor 运算。layout_values.py 展示命令参数、源码入口、缓冲区、检查及负对照；layout-evidence-sha256.txt 给出本轮脚本和结果 SHA。历史存在性的证据为 converter-source.txt、legacy-upstream-history.txt、old-launch-layout.txt、old-training-candidates.txt 及 old-ps-binding-support.txt。

## 旧 Worker 能复用什么，还缺哪项验收

冻结 Worker 的本地 GPT 入口 pretrain_gpt.py:44–45 加载 Di-PS 补丁，:115–117 使用 get_gpt_layer_local_spec 并传入 args.qk_layernorm。megatron/training/arguments.py:2037、2822 已提供 --add-qkv-bias 和 --qk-layernorm。外部仓 examples/multimodal/config.py:99–112 甚至已有 qwen2.5_7B 文本塔配置（SwiGLU、QKV bias、FFN 18944）；examples/multimodal/nvlm/sft_qwen2p5_7b_internvit_6b_video.sh:40、149、173 则加载 InternViT 多模态预训练并运行 examples/multimodal/train.py。其配置与算子可以复用，那个训练入口的功能与实验目标不同。

实际旧 Di-PS 文本示例 train_qwen3_8B_3dps.sh:154–174、287 的命令选 --qk-layernorm、36 层、hidden 4096、FFN 12288、词表 151936、8 KV groups，调用已打补丁的 pretrain_gpt.py。旧 PS 1c9eebb 部署文件 3dps/param_server/common/config.py:39 无 Qwen2.5 选项，:203 已有 grouped QKV bias 表项。已有证据支持复用外部 converter、真实张量打包、SwiGLU 与 GQA，尚没有 Di-PS 选型与实际配置能将同一批权重/词表载入旧 Worker+PS，完成本地更新、往返和使用 v2 的下一步训练。也没有记录证明实际操作者当年用了这个转换 CLI 或付出多少时间。本补验证明确排除“需要从零实现旧 HF 转换器或重写 QKV/gate 拼接”这项成本，仍不产生同目标旧 Di-PS 完工的行数。

