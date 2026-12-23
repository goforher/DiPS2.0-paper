import torch

ps_servers = {
    0: "",
    1: "",
}

USE_DLSLIME_RDMA_TRANSFER = False
NUM_PS = len(ps_servers)
model_type = "QWEN_3_8B"

MASTER_ADDR = ""
MASTER_PORT = 55500
ZMQ_PORT = 55503
GRPC_PORT = 55504
GRPC_TIMEOUT = 10.0  # second

UPDATE_METHOD = "partial_sync"  # sync or partial_sync or async_buffer

GRACE_TIME_IN_SECOND = 60
PARTIAL_SYNC_RATE_THRESHOLD = 1.0
PARTIAL_SYNC_WAIT_TIME = 300  # second
SOCKET_TIME_IN_SECOND = 300

PS_OFFLINE_THRESHOLD = 80  # second
GROUPS_OFFLINE_THRESHOLD = 80  # second
# PS_OFFLINE_THRESHOLD = 5 * 60 # second
# GROUPS_OFFLINE_THRESHOLD = 5 * 60 # second
ALIVE_CHECK_INTERVAL = 25  # second
DUMP_STATE_INTERVAL = 60  # second
HEARTBEAT_INTERVAL = 25  # second

CONSUME_TOKEN_WHEN_PS_SAVE_CKPT = 64*8*6 * 1024 * 1024  # 3B

master_server = f"{MASTER_ADDR}:{MASTER_PORT}"
grpc_servers = {ps_id: f"{server}:{GRPC_PORT}" for ps_id, server in ps_servers.items()}
zmq_servers = {ps_id: f"tcp://{server}:{ZMQ_PORT}" for ps_id, server in ps_servers.items()}

MODEL_TYPE_LIST = ["LLAMA_3_8B", "MOE_TEST", "QWEN_3_8B", "QWEN_3_30B_A3B", "QWEN_3_235B_A22B"]
MODEL_PARAM_DICT = dict()
MODEL_PARAM_DICT["LLAMA_3_8B"] = dict()
MODEL_PARAM_DICT["LLAMA_3_8B"]["NUM_LAYERS"] = 32
MODEL_PARAM_DICT["LLAMA_3_8B"]["MLP_RATIO"] = 3.5
MODEL_PARAM_DICT["LLAMA_3_8B"]["HIDDEN_SIZE"] = 4096
MODEL_PARAM_DICT["LLAMA_3_8B"]["NUM_ATTENTION_HEAD"] = 32
MODEL_PARAM_DICT["LLAMA_3_8B"]["NUM_KV_ATTENTION_HEAD"] = 8
MODEL_PARAM_DICT["LLAMA_3_8B"]["VOCAB_SIZE"] = 128256
MODEL_PARAM_DICT["LLAMA_3_8B"]["HEAD_DIM"] = 128
MODEL_PARAM_DICT["LLAMA_3_8B"]["NUM_EXPERTS"] = -1


MODEL_PARAM_DICT["QWEN_3_8B"] = dict()
MODEL_PARAM_DICT["QWEN_3_8B"]["NUM_LAYERS"] = 36
MODEL_PARAM_DICT["QWEN_3_8B"]["MLP_RATIO"] = 3
MODEL_PARAM_DICT["QWEN_3_8B"]["HIDDEN_SIZE"] = 4096
MODEL_PARAM_DICT["QWEN_3_8B"]["NUM_ATTENTION_HEAD"] = 32
MODEL_PARAM_DICT["QWEN_3_8B"]["NUM_KV_ATTENTION_HEAD"] = 8
MODEL_PARAM_DICT["QWEN_3_8B"]["VOCAB_SIZE"] = 151936
MODEL_PARAM_DICT["QWEN_3_8B"]["HEAD_DIM"] = 128
MODEL_PARAM_DICT["QWEN_3_8B"]["NUM_EXPERTS"] = -1


# QWEN_3_30B_A3B PP=4 EP=8
# embedding.word_embeddings.weight torch.Size([151936, 2048]) torch.bfloat16
# decoder.layers.11.input_layernorm.weight torch.Size([2048]) torch.bfloat16
# decoder.layers.11.self_attention.linear_proj.weight torch.Size([2048, 4096]) torch.bfloat16
# decoder.layers.11.self_attention.linear_qkv.weight torch.Size([5120, 2048]) torch.bfloat16
# decoder.layers.11.self_attention.q_layernorm.weight torch.Size([128]) torch.bfloat16
# decoder.layers.11.self_attention.k_layernorm.weight torch.Size([128]) torch.bfloat16
# decoder.layers.11.pre_mlp_layernorm.weight torch.Size([2048]) torch.bfloat16
# decoder.layers.11.mlp.router.weight torch.Size([128, 2048]) torch.bfloat16
# decoder.layers.11.mlp.experts.weight1 torch.Size([2048, 24576]) torch.bfloat16
# decoder.layers.11.mlp.experts.weight2 torch.Size([12288, 2048]) torch.bfloat16

# QWEN_3_30B_A3B PP=8 EP=4
# embedding.word_embeddings.weight torch.Size([151936, 2048]) torch.bfloat16
# decoder.layers.5.input_layernorm.weight torch.Size([2048]) torch.bfloat16
# decoder.layers.5.self_attention.linear_proj.weight torch.Size([2048, 4096]) torch.bfloat16
# decoder.layers.5.self_attention.linear_qkv.weight torch.Size([5120, 2048]) torch.bfloat16
# decoder.layers.5.self_attention.q_layernorm.weight torch.Size([128]) torch.bfloat16
# decoder.layers.5.self_attention.k_layernorm.weight torch.Size([128]) torch.bfloat16
# decoder.layers.5.pre_mlp_layernorm.weight torch.Size([2048]) torch.bfloat16
# decoder.layers.5.mlp.router.weight torch.Size([128, 2048]) torch.bfloat16
# decoder.layers.5.mlp.experts.weight1 torch.Size([2048, 49152]) torch.bfloat16
# decoder.layers.5.mlp.experts.weight2 torch.Size([24576, 2048]) torch.bfloat16

MODEL_PARAM_DICT["QWEN_3_30B_A3B"] = dict()
MODEL_PARAM_DICT["QWEN_3_30B_A3B"]["NUM_LAYERS"] = 48
MODEL_PARAM_DICT["QWEN_3_30B_A3B"]["MLP_RATIO"] = 3
MODEL_PARAM_DICT["QWEN_3_30B_A3B"]["HIDDEN_SIZE"] = 2048
MODEL_PARAM_DICT["QWEN_3_30B_A3B"]["NUM_ATTENTION_HEAD"] = 32
MODEL_PARAM_DICT["QWEN_3_30B_A3B"]["NUM_KV_ATTENTION_HEAD"] = 4
MODEL_PARAM_DICT["QWEN_3_30B_A3B"]["VOCAB_SIZE"] = 151936
MODEL_PARAM_DICT["QWEN_3_30B_A3B"]["HEAD_DIM"] = 128
MODEL_PARAM_DICT["QWEN_3_30B_A3B"]["NUM_EXPERTS"] = 128
MODEL_PARAM_DICT["QWEN_3_30B_A3B"]["MOE_INTERMEDIATE_SIZE"] = 768


MODEL_PARAM_DICT["QWEN_3_235B_A22B"] = dict()
MODEL_PARAM_DICT["QWEN_3_235B_A22B"]["NUM_LAYERS"] = 94
MODEL_PARAM_DICT["QWEN_3_235B_A22B"]["MLP_RATIO"] = 3
MODEL_PARAM_DICT["QWEN_3_235B_A22B"]["HIDDEN_SIZE"] = 4096
MODEL_PARAM_DICT["QWEN_3_235B_A22B"]["NUM_ATTENTION_HEAD"] = 64
MODEL_PARAM_DICT["QWEN_3_235B_A22B"]["NUM_KV_ATTENTION_HEAD"] = 4
MODEL_PARAM_DICT["QWEN_3_235B_A22B"]["VOCAB_SIZE"] = 151936
MODEL_PARAM_DICT["QWEN_3_235B_A22B"]["HEAD_DIM"] = 128
MODEL_PARAM_DICT["QWEN_3_235B_A22B"]["NUM_EXPERTS"] = 128
MODEL_PARAM_DICT["QWEN_3_235B_A22B"]["MOE_INTERMEDIATE_SIZE"] = 1536


if model_type not in MODEL_TYPE_LIST:
    model_type = "QWEN_3_8B"


NUM_LAYERS = MODEL_PARAM_DICT[model_type]["NUM_LAYERS"]
MLP_RATIO = MODEL_PARAM_DICT[model_type]["MLP_RATIO"]
HIDDEN_SIZE = MODEL_PARAM_DICT[model_type]["HIDDEN_SIZE"]
NUM_ATTENTION_HEAD = MODEL_PARAM_DICT[model_type]["NUM_ATTENTION_HEAD"]
NUM_KV_ATTENTION_HEAD = MODEL_PARAM_DICT[model_type]["NUM_KV_ATTENTION_HEAD"]
VOCAB_SIZE = MODEL_PARAM_DICT[model_type]["VOCAB_SIZE"]
HEAD_DIM = MODEL_PARAM_DICT[model_type]["HEAD_DIM"]
NUM_EXPERTS = MODEL_PARAM_DICT[model_type]["NUM_EXPERTS"]
MOE_INTERMEDIATE_SIZE = MODEL_PARAM_DICT[model_type].get("MOE_INTERMEDIATE_SIZE", 0)

model = dict(
    dtype=torch.bfloat16,
    num_layers=NUM_LAYERS,
    hidden_size=HIDDEN_SIZE,
    vocab_size=VOCAB_SIZE,
    num_attention_heads=NUM_ATTENTION_HEAD,
    num_kv_attention_heads=NUM_KV_ATTENTION_HEAD,
    mlp_ratio=MLP_RATIO,
    head_dim=HEAD_DIM,
    num_experts=NUM_EXPERTS,
    moe_intermediate_size=MOE_INTERMEDIATE_SIZE,
)


def get_chunks(num_layers, num_chunks):
    layer_idxs = list(range(num_layers))
    chunk_size = num_layers // num_chunks
    remaining_size = num_layers % num_chunks

    chunks = []
    start_idx = 0
    for _ in range(num_chunks - remaining_size):
        chunks.append(layer_idxs[start_idx : start_idx + chunk_size])
        start_idx += chunk_size

    if remaining_size == 0:
        return chunks

    chunk_size += 1
    for _ in range(num_chunks - remaining_size, num_chunks):
        chunks.append(layer_idxs[start_idx : start_idx + chunk_size])
        start_idx += chunk_size

    if num_chunks > 2:
        chunks[1][-1], chunks[-1][-1] = chunks[-1][-1], chunks[1][-1]

    return chunks


def get_param_shapes(config):
    """
    Given a configuration dictionary for a LLaMA2 model, this function computes and outputs
    the shapes of common parameters such as w1, w2, w3, wq, wk, wv, etc.

    Args:
        config (dict): Dictionary containing the model configuration.

    Returns:
        dict: A dictionary mapping parameter names to their shapes.
    """
    # Extract config parameters
    hidden_size = config.get("hidden_size")
    num_attention_heads = config.get("num_attention_heads")
    num_kv_attention_heads = config.get("num_kv_attention_heads")
    mlp_ratio = config.get("mlp_ratio")
    vocab_size = config.get("vocab_size")
    num_experts = config.get("num_experts")

    mlp_hidden_features = int(hidden_size * mlp_ratio)
    # multiple_of = 256
    # mlp_hidden_features = (mlp_hidden_features + 255) // 256 * 256
    # Compute per-head size
    attn_head_dim = config.get("head_dim")
    q_dim = attn_head_dim * num_attention_heads
    kv_dim = attn_head_dim * num_kv_attention_heads
    moe_intermediate_size = config.get('moe_intermediate_size')

    # Define parameter shapes and dtypes
    param_shapes = {
        "self_attention.q_layernorm.weight": {"shape": (attn_head_dim, ), "dtype": torch.bfloat16},
        "self_attention.k_layernorm.weight": {"shape": (attn_head_dim, ), "dtype": torch.bfloat16},
        "embedding.word_embeddings.weight": {"shape": (vocab_size, hidden_size), "dtype": torch.bfloat16},
        "input_layernorm.weight": {"shape": (hidden_size,), "dtype": torch.bfloat16},
        "self_attention.linear_proj.weight": {"shape": (hidden_size, attn_head_dim*num_attention_heads), "dtype": torch.bfloat16},
        "self_attention.linear_proj.bias": {"shape": (hidden_size,), "dtype": torch.bfloat16},
        "self_attention.linear_qkv.layer_norm_weight": {"shape": (hidden_size,), "dtype": torch.bfloat16},
        "self_attention.linear_qkv.layer_norm_bias": {"shape": (hidden_size,), "dtype": torch.bfloat16},
        "self_attention.linear_qkv.weight": {"shape": (int(q_dim + 2 * kv_dim), hidden_size), "dtype": torch.bfloat16},
        "self_attention.linear_qkv.bias": {"shape": (int(q_dim + 2 * kv_dim),), "dtype": torch.bfloat16},
        "pre_mlp_layernorm.weight": {"shape": (hidden_size,), "dtype": torch.bfloat16},
        "mlp.router.weight": {"shape": (num_experts, hidden_size), "dtype": torch.bfloat16},
        "mlp.linear_fc1.layer_norm_weight": {"shape": (hidden_size,), "dtype": torch.bfloat16},
        "mlp.linear_fc1.layer_norm_bias": {"shape": (hidden_size,), "dtype": torch.bfloat16},
        "mlp.linear_fc1.weight": {"shape": (int(mlp_hidden_features * 2), hidden_size), "dtype": torch.bfloat16},
        "mlp.linear_fc1.bias": {"shape": (int(mlp_hidden_features * 2),), "dtype": torch.bfloat16},
        "mlp.linear_fc2.bias": {"shape": (hidden_size,), "dtype": torch.bfloat16},
        "mlp.linear_fc2.weight": {"shape": (hidden_size, int(mlp_hidden_features)), "dtype": torch.bfloat16},
        "decoder.final_layernorm.weight": {"shape": (hidden_size,), "dtype": torch.bfloat16},
        "decoder.final_layernorm.bias": {"shape": (hidden_size,), "dtype": torch.bfloat16},
        "output_layer.weight": {"shape": (vocab_size, hidden_size), "dtype": torch.bfloat16},
        "pre_mlp_layernorm.bias": {"shape": (hidden_size, ), "dtype": torch.bfloat16},
        "input_layernorm.bias": {"shape": (hidden_size, ), "dtype": torch.bfloat16},
        "mlp.experts.weight1": {"shape": (hidden_size, moe_intermediate_size*num_experts*2), "dtype": torch.bfloat16},
        "mlp.experts.weight2": {"shape": (moe_intermediate_size*num_experts, hidden_size), "dtype": torch.bfloat16},
    }

    return param_shapes


ckpt = dict(
    auto_resume=False,
    load_ckpt_path="/mnt/cwai/pjlab_data_new_hpfs/caikun/129/models/Qwen3-30B-A3B-Base_for_ps_no_extra_state/model_optim_rng.pt",
    save_ckpt_path="./ps_ckpt",
)
layer_chunks = get_chunks(NUM_LAYERS, NUM_PS)
param_shapes = get_param_shapes(model)

optimizer = dict(
    name="nesterov",
    lr=0.8,
    momentum=0.9,
)

ENABLE_LOSS_CHECK_MODE = False
CHECK_GROUP_NORMS = True
grad = dict(
    use_ewma_outlier=False,
    ewma=dict(
        alpha=0.02,
        warmup_steps=5,
        base_threshold=3,
    ),
    use_weighted_avg=True,
    clip_pseudo_grad=1.0 if CHECK_GROUP_NORMS else None,
)
