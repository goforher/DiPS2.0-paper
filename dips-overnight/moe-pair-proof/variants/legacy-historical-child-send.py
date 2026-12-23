import os
import torch

import importlib
import random
import time

import concurrent
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core import parallel_state
from megatron.training import get_args

from param_server.common import config as ps_config
from param_server.common.config import param_shapes
from param_server.client.client import client, get_ps_id
from param_server.common import config
from param_server.proto.master_pb2 import (
    ComputeStatus,
    NormStatus,
    OperatorType,
    PullStatus,
    PushStatus,
)
from param_server.common.logger import get_logger
from param_server.common.logger import is_rank_for_log

logger = get_logger(__file__)

current_status_begin_timestamp = time.time()
status_history_list = []
status = 0
MOE_LAYER_KEY = 'mlp.experts'


def get_expert_data_parallel_rank():
    if hasattr(parallel_state, 'get_expert_data_parallel_rank'):
        # version >= 0.11.0
        return parallel_state.get_expert_data_parallel_rank()
    elif hasattr(parallel_state, 'get_data_modulo_expert_parallel_rank'):
        return parallel_state.get_data_modulo_expert_parallel_rank()
    else:
        raise RuntimeError('Unsupported megatron version')


def get_expert_data_parallel_group():
    if hasattr(parallel_state, 'get_expert_data_parallel_group'):
        # version >= 0.11.0
        return parallel_state.get_expert_data_parallel_group()
    elif hasattr(parallel_state, 'get_data_modulo_expert_parallel_group'):
        return parallel_state.get_data_modulo_expert_parallel_group()
    else:
        raise RuntimeError('Unsupported megatron version')


def query_push_status(dp_rank, tp_rank, cp_rank, consume_tokens):
    status = 0
    while dp_rank == 0 and tp_rank == 0 and cp_rank == 0 and parallel_state.is_pipeline_first_stage():
        if not client.master_alive:
            logger.warning("Master Error: Master is not detected, skip sync with ps.")
            break

        op = client.update_push_status(PushStatus.PUSH_STATUS_START)
        if op == OperatorType.PUSH:
            status = 1
            break

        if op == OperatorType.IGNORE:
            logger.warning(f"PS Error: ignore pushing weight to ps, {consume_tokens=}")
            break

        if op == OperatorType.PULL:
            status = 2
            logger.warning(f"skip pushing weight to ps, will direct pull weight, {consume_tokens=}")
            break

        if op == OperatorType.RETRY:
            time.sleep(5)

    return status


def _broadcast_object_list(dp_rank, tp_rank, cp_rank, object_list):
    # by the reverse order of tp-cp-ep-dp-pp  
    # get_data_parallel_group
    if dp_rank == 0 and tp_rank == 0 and cp_rank == 0 and parallel_state.get_pipeline_model_parallel_world_size() > 1:
        src = parallel_state.get_pipeline_model_parallel_first_rank()
        dist.broadcast_object_list(object_list, src=src, group=parallel_state.get_pipeline_model_parallel_group())
    
    if dp_rank == 0 and tp_rank == 0:
        src = parallel_state.get_context_parallel_global_ranks()[0]
        dist.broadcast_object_list(object_list, src=src, group=parallel_state.get_context_parallel_group())

    if dp_rank == 0:
        src = parallel_state.get_tensor_model_parallel_src_rank()
        dist.broadcast_object_list(object_list, src=src, group=parallel_state.get_tensor_model_parallel_group())

    src = parallel_state.get_data_parallel_src_rank()
    dist.broadcast_object_list(object_list, src=src, group=parallel_state.get_data_parallel_group())


def try_load_model_ckpt_from_ps(models, optimizer):
    ckpt_status = client_recv_ckpt_status()
    load_from_ps = True
    if ckpt_status == 0:
        logger.error("No ps checkpoint available, skip loading checkpoint from ps.")
        load_from_ps = False

    if load_from_ps:
        ret = client_recv(models, optimizer=optimizer, request_for_ckpt=True, dynamic_config=ps_config, use_rdma=ps_config.USE_DLSLIME_RDMA_TRANSFER)
        if ret and optimizer is not None and config.ENABLE_LOSS_CHECK_MODE:
            optimizer.reload_model_params()
        logger.info("Successfully load model ckpt from ps")
    

def try_interact_with_param_server(models, optimizer, consume_tokens):
    if is_rank_for_log():
        start_ts = time.time()
        logger.info("start try_interact_with_param_server")

    dp_rank = parallel_state.get_data_parallel_rank()
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    cp_rank = parallel_state.get_context_parallel_rank()
    
    # 1. query whether can push weight
    status = query_push_status(dp_rank, tp_rank, cp_rank, consume_tokens)

    if is_rank_for_log():
        end_update_push_status_ts = time.time()
        logger.info(f"finish call update_push_status, cost: {end_update_push_status_ts-start_ts:.3f}")

    # 2. broadcast query result
    object_list = [status]
    _broadcast_object_list(dp_rank, tp_rank, cp_rank, object_list)

    if is_rank_for_log():
        end_broadcast_update_push_status_ts = time.time()
        logger.info(
            "finish broadcast update_push_status, cost: "
            f"{end_broadcast_update_push_status_ts-end_update_push_status_ts:.3f}"
        )

    if object_list[0] == 0:
        return

    dynamic_config = importlib.reload(config)
    assert dynamic_config is not None

    # 3. status=1: send weight + query compute status + pull weight, status=2: query compute status + pull weight
    send_status = 0
    if object_list[0] == 1:
        send_status = client_send(models, consume_tokens, dynamic_config)
        if is_rank_for_log():
            end_client_send_ts = time.time()
            logger.info(f"finish client send, cost: {end_client_send_ts-end_broadcast_update_push_status_ts:.3f}")
    else:
        end_client_send_ts = time.time()
        assert object_list[0] == 2, f"unexpect status: {object_list[0]}"

    if send_status != 0:
        status = 0
        logger.error(f"Get abnormal sending status: {send_status}. Pass client receiving.")
        return

    status = 2

    # 4. query compute status
    start_query_compute_status_ts = time.time()
    compute_status = query_compute_status_and_broadcast(dp_rank, tp_rank, cp_rank)
    end_query_compute_status_ts = time.time()
    logger.info(f"finish query compute status and broadcast, cost: {end_query_compute_status_ts-start_query_compute_status_ts:.3f}")
    # 5. pull weight
    if compute_status == ComputeStatus.COMPUTE_SUCCESS:
        client_recv(models, optimizer, dynamic_config=dynamic_config, use_rdma=config.USE_DLSLIME_RDMA_TRANSFER)
        if is_rank_for_log():
            end_client_recv_ts = time.time()
            logger.info(f"finish client recv, cost: {end_client_recv_ts-end_query_compute_status_ts:.3f}")
    else:
        logger.error(f"Get abnormal computing status: {compute_status}. Pass client receiving.")
    
    status = 0

    if is_rank_for_log():
        end_ts = time.time()
        logger.info(
            f"finish try_interact_with_param_server, total cost: {end_ts-start_ts:.3f}, "
            f"client send cost: {end_client_send_ts-end_broadcast_update_push_status_ts:.3f} "
            f"client wait compute finish cost: {end_query_compute_status_ts-start_query_compute_status_ts:.3f} "
            f"client recv cost: {end_ts-end_query_compute_status_ts:.3f}"
        )


def client_send(models, consume_tokens, dynamic_config):
    send_state_dict = {}
    for model in models:
        stage_dict = get_send_state_dict(model)
        send_state_dict.update(stage_dict)

    dp_rank = parallel_state.get_data_parallel_rank()
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    cp_rank = parallel_state.get_context_parallel_rank()

    send_status = 0
    if dp_rank == 0 and tp_rank == 0 and cp_rank == 0:
        assert len(send_state_dict) > 0
        # Send updates for each layer
        layer_idxs = list(send_state_dict.keys())
        random.shuffle(layer_idxs)
        logger.info(f"shuffle send layer idx: {layer_idxs}")

        if config.USE_DLSLIME_RDMA_TRANSFER:
            ps_server_state_dict = {zmq_server: {} for _, zmq_server in dynamic_config.zmq_servers.items()}
            for layer_id in layer_idxs:
                layer_state_dict = send_state_dict[layer_id]
                ps_id = get_ps_id(layer_id, dynamic_config.layer_chunks)
                if ps_id == -1:
                    raise ValueError(f"Failed to find PS ID for layer {layer_id}.")
                ps_server = dynamic_config.zmq_servers[ps_id]
                ps_server_state_dict[ps_server][int(layer_id)] = layer_state_dict
            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = [
                    executor.submit(client.send_update_rdma, ps_server, p_state_dict)
                    for ps_server, p_state_dict in ps_server_state_dict.items()
                ]
                for future in concurrent.futures.as_completed(futures):
                    future.result()
        else:
            for layer_id in layer_idxs:
                layer_state_dict = send_state_dict[layer_id]
                ps_id = get_ps_id(layer_id, dynamic_config.layer_chunks)
                if ps_id == -1:
                    raise ValueError(f"Failed to find PS ID for layer {layer_id}.")
                ps_server = dynamic_config.zmq_servers[ps_id]
                send_status = client.send_update(ps_server, layer_id, layer_state_dict)
                if send_status == 1:
                     break
        if parallel_state.get_pipeline_model_parallel_world_size() > 1:
            dist.barrier(group=parallel_state.get_pipeline_model_parallel_group())
            if parallel_state.is_pipeline_first_stage():
                if send_status == 0:
                    # TODO(caikun): need retry to ensure success
                    client.update_push_status(PushStatus.PUSH_STATUS_FINISH, consume_tokens=consume_tokens)
                else:
                    client.update_push_status(PushStatus.PUSH_STATUS_FAIL, consume_tokens=consume_tokens)
                    logger.warning("Sending error. Skip sync with ps.")
        else:
            if send_status == 0:
                # TODO(caikun): need retry to ensure success
                client.update_push_status(PushStatus.PUSH_STATUS_FINISH, consume_tokens=consume_tokens)
            else:
                client.update_push_status(PushStatus.PUSH_STATUS_FAIL, consume_tokens=consume_tokens)
                logger.warning("Sending error. Skip sync with ps.")

    # check sending status
    status_tensor = torch.tensor(send_status, dtype=torch.int, device=torch.device(f"cuda:{torch.cuda.current_device()}"))
    dist.all_reduce(status_tensor, op=dist.ReduceOp.SUM)
    send_error = status_tensor.item() > 0
    if send_error:
        return 1
    return 0


def query_compute_status_and_broadcast(dp_rank, tp_rank, cp_rank):
    compute_status = ComputeStatus.COMPUTE_STATUS_UNKNOWN
    if dp_rank == 0 and tp_rank == 0 and cp_rank == 0 and parallel_state.is_pipeline_first_stage():
        while True:
            compute_status = client.query_compute_status()
            if compute_status == ComputeStatus.COMPUTE_SUCCESS:
                logger.info("ps compute weight successfully, ready to pull.")
                client.update_pull_status(PullStatus.PULL_STATUS_START)
                break
            elif compute_status == ComputeStatus.COMPUTE_FAIL:
                logger.error("ps compute weight fail.")
                break
            elif compute_status in (
                ComputeStatus.COMPUTING,
                ComputeStatus.RECEIVING,
                NormStatus.NORM_COMPUTING,
            ):
                logger.info(f"Waiting for updates, current status: {compute_status}")
            else:
                logger.error(f"Unknown status: {compute_status}")
                break
            time.sleep(1)

    # broadcast computing status
    object_list = [compute_status]
    _broadcast_object_list(dp_rank, tp_rank, cp_rank, object_list)
    return object_list[0]

send_state_dict = None
def client_recv(models, optimizer: torch.optim.Optimizer = None, request_for_ckpt: bool = False, dynamic_config=None, use_rdma=False):
    dp_rank = parallel_state.get_data_parallel_rank()
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    cp_rank = parallel_state.get_context_parallel_rank()

    global send_state_dict
    if use_rdma and send_state_dict is None:
        send_state_dict = {}
        for model in models:
            stage_dict = get_send_state_dict(model)
            send_state_dict.update(stage_dict)

    # Receive updates for each layer
    all_recv_state_dict = {}
    recv_status = 0
    if dp_rank == 0 and tp_rank == 0 and cp_rank == 0:
        if use_rdma:
            logger.info("begin dlslime RDMA RECV")
            layer_idxs = list(send_state_dict.keys())
            ps_server_state_dict = {zmq_server: {} for _, zmq_server in dynamic_config.zmq_servers.items()}
            logger.info(f"Receiving: {layer_idxs} from PS Server ...")
            for layer_id in layer_idxs:
                layer_state_dict = send_state_dict[layer_id]
                ps_id = get_ps_id(layer_id, dynamic_config.layer_chunks)
                if ps_id == -1:
                    raise ValueError(f"Failed to find PS ID for layer {layer_id}.")
                ps_server = dynamic_config.zmq_servers[ps_id]
                ps_server_state_dict[ps_server][int(layer_id)] = layer_state_dict
                all_recv_state_dict.update(layer_state_dict)

            with ThreadPoolExecutor(max_workers=4) as executor:
                futures = [
                    executor.submit(client.recv_update_rdma, ps_server, p_state_dict)
                    for ps_server, p_state_dict in ps_server_state_dict.items()
                ]
                for future in concurrent.futures.as_completed(futures):
                    future.result()
            logger.info(f"Successfully received updates layer {layer_idxs}.")
        else:
            for model in models:
                for layer_id in range(model.first_layer, model.last_layer):

                    ps_id = get_ps_id(layer_id, dynamic_config.layer_chunks)
                    if ps_id == -1:
                        raise ValueError(f"Failed to find PS ID for layer {layer_id}.")
                    ps_server = dynamic_config.zmq_servers[ps_id]

                    # try to recive layer statet dict
                    recv_state_dict = None
                    retry_time = 0
                    while recv_state_dict is None and retry_time < 3:
                        _, recv_state_dict = client.receive_updates(ps_server, layer_id)
                        retry_time += 1
                        time.sleep(0.5)

                    if recv_state_dict is None:
                        logger.error(
                            f"Error: Unsuccessfully received updates for layer {layer_id}. The recv_state_dict is None."
                        )
                        recv_status = 1
                        break

                    all_recv_state_dict.update(recv_state_dict)
                    logger.info(f"Successfully received updates for layer {layer_id}.")

        if parallel_state.get_pipeline_model_parallel_world_size() > 0:
            dist.barrier(group=parallel_state.get_pipeline_model_parallel_group())
            if parallel_state.is_pipeline_first_stage():
                if request_for_ckpt:
                    client.request_ckpt_status(PullStatus.PULL_STATUS_FINISH)
                else:
                    client.update_pull_status(PullStatus.PULL_STATUS_FINISH)
        else:
            if request_for_ckpt:
                client.request_ckpt_status(PullStatus.PULL_STATUS_FINISH)
            else:
                client.update_pull_status(PullStatus.PULL_STATUS_FINISH)

    # cuda -> device name
    status_tensor = torch.tensor(recv_status, dtype=torch.int, device=torch.device(f"cuda:{torch.cuda.current_device()}"))
    # default group=all groups
    dist.all_reduce(status_tensor, op=dist.ReduceOp.SUM)
    recv_error = status_tensor.item() > 0

    if is_rank_for_log():
        start_ts = time.time()

    if not recv_error:
        recover_local_state(models, optimizer, all_recv_state_dict)
    else:
        logger.error("recv_error occur. Skip recover_local_state.")

    if is_rank_for_log():
        end_ts = time.time()
        logger.info(f"recover_local_state cost: {end_ts-start_ts:.3f}")
    return not recv_error


def get_send_state_dict(model):
    send_state_dict = get_send_state_dict_tpcp(model)
    if parallel_state.get_expert_model_parallel_world_size() > 1:
        moe_layer_state_dict = get_send_state_dict_ep(model)

        assert send_state_dict.keys() == moe_layer_state_dict.keys(), "layers should be same"
        for layer_id, value in moe_layer_state_dict.items():
            send_state_dict[layer_id].update(value)
    return send_state_dict


def get_send_state_dict_ep(model):
    assert parallel_state.get_expert_tensor_parallel_world_size() == 1, "3dps not support expert tensor parallel mode"
    args = get_args()
    if args.moe_grouped_gemm:
        return get_send_state_dict_ep_using_grouped_mlp(model)
    return get_send_state_dict_ep_using_sequential_mlp(model)


def get_send_state_dict_ep_using_grouped_mlp(model):
    ep_dst = torch.distributed.get_process_group_ranks(parallel_state.get_expert_model_parallel_group())[0]
    ep_world_size = parallel_state.get_expert_model_parallel_world_size()
    num_expert_per_rank = model.config.num_moe_experts // ep_world_size
    hidden_size = config.HIDDEN_SIZE

    if parallel_state.get_expert_data_parallel_rank() == 0:
        if is_rank_for_log():
            start_ts = time.time()

        state_dict = model.state_dict()
        # The state dict to be sent to PS
        send_state_dict = {}
        for fqn, tensor in state_dict.items():
            if fqn.endswith("_extra_state") or MOE_LAYER_KEY not in fqn:
                continue

            if torch.distributed.get_rank() == ep_dst:
                gather_list = [torch.empty_like(tensor) for _ in range(ep_world_size)]
            else:
                gather_list = None
            dist.gather(tensor, gather_list, dst=ep_dst, group=parallel_state.get_expert_model_parallel_group())

            if torch.distributed.get_rank() == ep_dst:
                if 'mlp.experts.weight2' in fqn:
                    complete_tensor = torch.cat(gather_list, dim=0).contiguous().cpu()
                else:
                    for i in range(len(gather_list)):
                        gather_list[i] = gather_list[i].view(num_expert_per_rank, hidden_size, -1).contiguous()
                    complete_tensor = torch.cat(gather_list, dim=0).contiguous()
                    complete_tensor = complete_tensor.view(hidden_size, -1).contiguous().cpu()

                # moe layer key: decoder.layers.5.mlp.experts.weight1
                key_info = fqn.split(".")
                layer_idx = int(key_info[2]) + model.first_layer
                key_info[2] = str(layer_idx)
                layer_key = '.'.join(key_info)
                if layer_idx not in send_state_dict:
                    send_state_dict[layer_idx] = dict()
                send_state_dict[layer_idx][layer_key] = complete_tensor

        if is_rank_for_log():
            end_ts = time.time()
            logger.info(f"get_send_state_dict_ep cost: {end_ts-start_ts:.3f}")
        return send_state_dict
    return {}


def get_send_state_dict_ep_using_sequential_mlp(model):
    ep_dst = torch.distributed.get_process_group_ranks(parallel_state.get_expert_model_parallel_group())[0]
    ep_world_size = parallel_state.get_expert_model_parallel_world_size()
    num_expert_per_rank = model.config.num_moe_experts // ep_world_size

    if parallel_state.get_expert_data_parallel_rank() == 0:
        if is_rank_for_log():
            start_ts = time.time()

        state_dict = model.state_dict()
        # The state dict to be sent to PS
        send_state_dict = {}
        for fqn, tensor in state_dict.items():
            
            if fqn.endswith("_extra_state") or MOE_LAYER_KEY not in fqn:
                continue

            if torch.distributed.get_rank() == ep_dst:
                gather_list = [torch.empty_like(tensor) for _ in range(ep_world_size)]
            else:
                gather_list = None
            dist.gather(tensor, gather_list, dst=ep_dst, group=parallel_state.get_expert_model_parallel_group())

            if torch.distributed.get_rank() == ep_dst:
                complete_tensor = torch.cat(gather_list, dim=0)
                complete_tensor = complete_tensor.contiguous()
                expert_tensors = list(torch.chunk(complete_tensor, ep_world_size, dim=0))
                # fqn is like "decoder.layers.0.mlp.experts.local_experts.0.linear_fc2.weight"
                key_info = fqn.split(".")
                layer_idx = int(key_info[2]) + model.first_layer
                key_info[2] = str(layer_idx)
                expert_idx = int(key_info[6])
                layer_key_prefix = '.'.join(key_info[:6])
                layer_key_post = '.'.join(key_info[7:])
                if layer_idx not in send_state_dict:
                    send_state_dict[layer_idx] = dict()

                for ep_rank in range(ep_world_size):
                    layer_key = layer_key_prefix + "." + str(expert_idx + ep_rank * num_expert_per_rank) + "." + layer_key_post
                    send_state_dict[layer_idx][layer_key] = expert_tensors[ep_rank].contiguous().to("cpu")

        if is_rank_for_log():
            end_ts = time.time()
            logger.info(f"get_send_state_dict_ep cost: {end_ts-start_ts:.3f}")
        return send_state_dict
    return {}


def get_send_state_dict_tpcp(model):
    if parallel_state.get_data_parallel_rank() == 0 and parallel_state.get_context_parallel_rank() == 0:
        if is_rank_for_log():
            start_ts = time.time()
        state_dict = model.state_dict()
        
        tp_dst = parallel_state.get_tensor_model_parallel_src_rank()
        tp_world_size = parallel_state.get_tensor_model_parallel_world_size()

        # The state dict to be sent to PS
        send_state_dict = {}
        # global layer_id
        layer_idx_offset = model.first_layer
        layer_idx = 0
        
        # sorted 
        for fqn, tensor in state_dict.items():            
            if fqn.endswith("_extra_state") or MOE_LAYER_KEY in fqn:
                continue
            
            if "layers" in fqn:
                if str(layer_idx) not in fqn:
                    assert str(layer_idx + 1) in fqn
                    layer_idx += 1
            
            global_fqn = fqn
            if fqn.startswith("decoder.layers"):
                fqn_split = fqn.split(".")
                fqn_split[2] = str(layer_idx + layer_idx_offset)
                fqn = ".".join(fqn_split)
                global_fqn = ".".join(fqn_split[3:])
            
            complete_size = param_shapes[global_fqn]["shape"]

            # find tp splited dim
            dim = -1
            for i in range(len(complete_size)):
                if complete_size[i] != tensor.shape[i]:
                    dim = i
                    break

            # dp0 tp0 gather from other tp ranks
            if dim >= 0:
                if torch.distributed.get_rank() == tp_dst:
                    gather_list = [torch.empty_like(tensor) for _ in range(tp_world_size)]
                else:
                    gather_list = None
                dist.gather(tensor, gather_list, dst=tp_dst, group=parallel_state.get_tensor_model_parallel_group())

            if torch.distributed.get_rank() == tp_dst:
                if dim >= 0:
                    # cat splited tensors into the complete tensor
                    if "linear_fc1.weight" in fqn:
                        assert dim == 0
                        w1, w2 = zip(*(torch.chunk(t, 2) for t in gather_list))
                        complete_tensor = torch.cat((torch.cat(w1), torch.cat(w2)))
                    else:
                        complete_tensor = torch.cat(gather_list, dim=dim)
                else:
                    # For norm layer, it is not splitted by tp.
                    complete_tensor = tensor.clone()

                assert list(complete_size) == list(complete_tensor.shape)
                if int(layer_idx + layer_idx_offset) not in send_state_dict:
                    send_state_dict[layer_idx + layer_idx_offset] = {}
                send_state_dict[layer_idx + layer_idx_offset][fqn] = complete_tensor.to("cpu")

        if is_rank_for_log():
            end_ts = time.time()
            logger.info(f"get_send_state_dict_tp cost: {end_ts-start_ts:.3f}")
        return send_state_dict
    return {}


def recover_local_state(models, optimizer, recv_state_dict):
    if is_rank_for_log():
        logger.info("Begin to recover local state dict.")
        start_ts = time.time()

    recover_local_state_tpcp(models, recv_state_dict)
    if parallel_state.get_expert_model_parallel_world_size() > 1:
        recover_local_state_ep(models, recv_state_dict)

    assert optimizer is not None
    if optimizer is not None and not config.ENABLE_LOSS_CHECK_MODE:
        if is_rank_for_log():
            logger.info("Optimizer is not none. Begin to reload_zero_fp32_buff.")
        optimizer.reload_model_params()
    else:
        if is_rank_for_log():
            logger.info("Optimizer is none. Skip reload_zero_fp32_buff.")

    if is_rank_for_log():
        end_ts = time.time()
        logger.info(f"Finish recover local state dict, cost: {end_ts-start_ts:.3f}")


def _filter_moe_state_dict_using_sequential_mlp(state_dict, num_expert_per_rank):
    layer2tensor = dict()
    for key, tensor in state_dict.items():
        if MOE_LAYER_KEY not in key:
            continue
        
        # moe layer key: decoder.layers.0.mlp.experts.local_experts.0.linear_fc2.weight
        key_info = key.split(".")
        layer_idx = int(key_info[2])
        expert_idx = int(key_info[6])
        tensor_name = key_info[7]   # linear_fc1/linear_fc2
        if layer_idx not in layer2tensor:
            layer2tensor[layer_idx] = dict()
        if tensor_name not in layer2tensor[layer_idx]:
            layer2tensor[layer_idx][tensor_name] = dict()
        layer2tensor[layer_idx][tensor_name][expert_idx] = tensor

    result = dict()
    for layer_id, mlp_tensor_dict in layer2tensor.items():
        for tensor_name, expert2tensor in mlp_tensor_dict.items():
            expert_tensor_list = [expert2tensor[k] for k in sorted(expert2tensor.keys())]
            if layer_id not in result:
                result[layer_id] = dict()            
            if tensor_name not in result[layer_id]:
                result[layer_id][tensor_name] = dict()
            for expert_idx in range(num_expert_per_rank):
                result[layer_id][tensor_name][expert_idx] = expert_tensor_list[expert_idx::num_expert_per_rank]
    return result


def recover_local_state_ep(models, recv_state_dict):
    assert parallel_state.get_expert_tensor_parallel_world_size() == 1, "3dps not support expert tensor parallel mode"
    args = get_args()
    if args.moe_grouped_gemm:
        return recover_local_state_ep_using_grouped_mlp(models, recv_state_dict)
    return recover_local_state_ep_using_sequential_mlp(models, recv_state_dict)


def get_dim(complete_tensor, split_tensor):
    assert complete_tensor.dim() == split_tensor.dim(), f"{complete_tensor.dim()=} must equal {split_tensor.dim()=}"
    for dim in range(complete_tensor.dim()):
        if complete_tensor.shape[dim] != split_tensor.shape[dim]:
            return dim
    assert False, f"{complete_tensor.shape=} should not equal to {split_tensor.shape=}"


def recover_local_state_ep_using_grouped_mlp(models, recv_state_dict):
    ep_rank = parallel_state.get_expert_model_parallel_rank()
    ep_src = torch.distributed.get_process_group_ranks(parallel_state.get_expert_model_parallel_group())[0]
    epdp_src = torch.distributed.get_process_group_ranks(get_expert_data_parallel_group())[0]
    ep_world_size = parallel_state.get_expert_model_parallel_world_size()
    num_experts = config.NUM_EXPERTS
    hidden_size = config.HIDDEN_SIZE
    recv_moe_state_dict = _filter_moe_state_dict_using_grouped_mlp(recv_state_dict)

    for model in models:
        local_state_dict = model.state_dict()
        for fqn, tensor in local_state_dict.items():
            if fqn.endswith("_extra_state") or MOE_LAYER_KEY not in fqn:
                continue

            recv_tensor = torch.empty_like(tensor)
            if get_expert_data_parallel_rank() == 0:
                if torch.distributed.get_rank() == ep_src:
                    key_info = fqn.split(".")
                    layer_idx = int(key_info[2]) + model.first_layer
                    tensor_name = '.'.join(key_info[3:])

                    expert_tensor = recv_moe_state_dict[layer_idx][tensor_name]
                    if "mlp.experts.weight1" in fqn:
                        expert_tensor = expert_tensor.view(num_experts, hidden_size, -1)
                        scatter_list = list(torch.chunk(expert_tensor, ep_world_size, dim=0))
                        for i in range(len(scatter_list)):
                            scatter_list[i] = scatter_list[i].view(hidden_size, -1).contiguous()
                            scatter_list[i] = scatter_list[i].to(tensor.device).to(tensor.dtype)
                    else:
                        expert_tensor = expert_tensor.view(num_experts, -1, hidden_size)
                        scatter_list = list(torch.chunk(expert_tensor, ep_world_size, dim=0))
                        for i in range(len(scatter_list)):
                            scatter_list[i] = scatter_list[i].view(-1, hidden_size).contiguous()
                            scatter_list[i] = scatter_list[i].to(tensor.device).to(tensor.dtype)
                else:
                    scatter_list = None

                dist.scatter(recv_tensor, scatter_list, src=ep_src, group=parallel_state.get_expert_model_parallel_group())

            # epdp0 broadcast to other dp ranks
            dist.broadcast(recv_tensor, src=epdp_src, group=get_expert_data_parallel_group())
            tensor.data.copy_(recv_tensor.data)


def _filter_moe_state_dict_using_grouped_mlp(state_dict):
    layer2tensor = dict()
    for key, tensor in state_dict.items():
        if MOE_LAYER_KEY not in key:
            continue

        # moe layer key: decoder.layers.5.mlp.experts.weight1
        key_info = key.split(".")
        layer_idx = int(key_info[2])
        tensor_name = '.'.join(key_info[3:])   # mlp.experts.weight1
        if layer_idx not in layer2tensor:
            layer2tensor[layer_idx] = dict()
        layer2tensor[layer_idx][tensor_name] = tensor
    return layer2tensor


def recover_local_state_ep_using_sequential_mlp(models, recv_state_dict):
    for model in models:
        ep_rank = parallel_state.get_expert_model_parallel_rank()
        ep_src = torch.distributed.get_process_group_ranks(parallel_state.get_expert_model_parallel_group())[0]
        epdp_src = torch.distributed.get_process_group_ranks(get_expert_data_parallel_group())[0]
        ep_world_size = parallel_state.get_expert_model_parallel_world_size()

        recv_moe_state_dict = _filter_moe_state_dict_using_sequential_mlp(recv_state_dict, model.config.num_moe_experts // ep_world_size)
        local_state_dict = model.state_dict()
    
        for fqn, tensor in local_state_dict.items():
            if fqn.endswith("_extra_state") or MOE_LAYER_KEY not in fqn:
                continue

            recv_tensor = torch.empty_like(tensor)
            if get_expert_data_parallel_rank() == 0:
                if torch.distributed.get_rank() == ep_src:
                    key_info = fqn.split(".")
                    layer_idx = int(key_info[2]) + model.first_layer
                    expert_idx = int(key_info[6])
                    tensor_name = key_info[7]
                    expert_tensors = recv_moe_state_dict[layer_idx][tensor_name][expert_idx]
                    complete_tensor = torch.cat(expert_tensors, dim=0)
                    complete_tensor = complete_tensor.to(tensor.device).to(tensor.dtype).contiguous()
                    scatter_list = list(torch.chunk(complete_tensor, ep_world_size, dim=0))
                    for i in range(len(scatter_list)):
                        scatter_list[i] = scatter_list[i].contiguous()
                else:
                    scatter_list = None

                dist.scatter(recv_tensor, scatter_list, src=ep_src, group=parallel_state.get_expert_model_parallel_group())

            # epdp0 broadcast to other dp ranks
            dist.broadcast(recv_tensor, src=epdp_src, group=get_expert_data_parallel_group())
            tensor.data.copy_(recv_tensor.data)


def recover_local_state_tpcp(models, recv_state_dict):
    for model in models:
        local_state_dict = model.state_dict()

        tp_src = parallel_state.get_tensor_model_parallel_src_rank()
        dp_src = parallel_state.get_data_parallel_src_rank()
        cp_src = parallel_state.get_context_parallel_global_ranks()[0]
        tp_world_size = parallel_state.get_tensor_model_parallel_world_size()
        
        layer_idx_offset = model.first_layer
        
        for fqn, tensor in local_state_dict.items():
            if fqn.endswith("_extra_state") or MOE_LAYER_KEY in fqn:
                continue
            
            global_fqn = fqn
            if fqn.startswith("decoder.layers"):
                fqn_split = fqn.split(".")
                
                layer_idx = int(fqn_split[2]) + layer_idx_offset
                fqn_split[2] = str(layer_idx)
                fqn = ".".join(fqn_split)
                global_fqn = ".".join(fqn_split[3:])            
            
            complete_size = param_shapes[global_fqn]["shape"]
            recv_tensor = torch.empty_like(tensor)
            
            # dp0 tp0 scatter tensor list to other tp ranks
            if parallel_state.get_data_parallel_rank() == 0 and torch.distributed.get_rank() == cp_src:
                if torch.distributed.get_rank() == tp_src:
                    assert fqn in recv_state_dict, f"{fqn} not in dict"

                    # find tp split dim
                    dim = -1
                    for i in range(len(complete_size)):
                        if complete_size[i] != tensor.shape[i]:
                            dim = i
                            break

                    complete_tensor = recv_state_dict[fqn]
                    complete_tensor = complete_tensor.to(tensor.device).to(tensor.dtype)
                    if dim >= 0:
                        # split complete_tensor into tp tensor list
                        if "linear_fc1.weight" in fqn:
                            w12_list = list(torch.chunk(complete_tensor, 2 * tp_world_size, dim=dim))
                            scatter_list = [
                                torch.cat((w12_list[i], w12_list[i + tp_world_size]), dim=dim)
                                for i in range(tp_world_size)
                            ]
                        else:
                            scatter_list = list(torch.chunk(complete_tensor, tp_world_size, dim=dim))
                        for i in range(len(scatter_list)):
                            scatter_list[i] = scatter_list[i].contiguous()
                    else:
                        # For norm layer, directly scatter
                        scatter_list = [complete_tensor] * tp_world_size
                else:
                    scatter_list = None

                dist.scatter(recv_tensor, scatter_list, src=tp_src, group=parallel_state.get_tensor_model_parallel_group())

            if parallel_state.get_data_parallel_rank() == 0:
                # cp0 broadcast to other cp ranks
                dist.broadcast(recv_tensor, src=cp_src, group=parallel_state.get_context_parallel_group())
            # dp0 broadcast to other dp ranks
            dist.broadcast(recv_tensor, src=dp_src, group=parallel_state.get_data_parallel_group())
            tensor.data.copy_(recv_tensor.data)


def client_recv_ckpt_status():
    dp_rank = parallel_state.get_data_parallel_rank()
    tp_rank = parallel_state.get_tensor_model_parallel_rank()
    cp_rank = parallel_state.get_context_parallel_rank()

    ckpt_status = 0
    retry_print_flag = False
    while dp_rank == 0 and tp_rank == 0 and cp_rank == 0 and parallel_state.is_pipeline_first_stage():
        op = client.request_ckpt_status(PullStatus.PULL_STATUS_START)
        if op == OperatorType.PULL:
            ckpt_status = 1
            break
        elif op == OperatorType.IGNORE:
            logger.warning("ignore pull weight from ps.")
            break
        elif op == OperatorType.RETRY:
            if not retry_print_flag:
                logger.info("retry to pull weight from ps.")
                retry_print_flag = True
            time.sleep(1)

    object_list = [ckpt_status]
    _broadcast_object_list(dp_rank, tp_rank, cp_rank, object_list)
    return object_list[0]


from threading import Lock
lock = Lock()

def update_status_history():
    with lock:
        global current_status_begin_timestamp
        global status_history_list
        current_status_interval = dict(status_name = status, begin_timestamp = current_status_begin_timestamp, end_timestamp=time.time())
        current_status_begin_timestamp = current_status_interval["end_timestamp"]
        if len(status_history_list) != 0 and status_history_list[-1]["status_name"] == current_status_interval["status_name"]:
            current_status_interval["begin_timestamp"] = status_history_list[-1]["begin_timestamp"]
            status_history_list.pop()
        status_history_list.append(current_status_interval)
    
def get_current_status():
    with lock:
        global status
        return status

def get_history_status_list():
    with lock:
        global status_history_list
        return status_history_list

