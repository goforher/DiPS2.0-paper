from megatron.core import parallel_state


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
