"""Native Megatron GroupedMLP with an explicit differentiable BF16 boundary.

The pinned grouped_gemm 1.1.4 CUDA kernels accept BF16 only. Persistent weights
and AdamW states stay FP32; no cached cast survives an optimizer update/PS pull.
"""

import torch
from megatron.core.transformer.moe.experts import GroupedMLP


class BF16GroupedExperts(torch.nn.Module):
    def __init__(self, num_local_experts, config):
        super().__init__()
        self.impl = GroupedMLP(num_local_experts, config)

    def forward(self, hidden, tokens_per_expert):
        parameters = {
            name: value.to(torch.bfloat16) for name, value in self.impl.named_parameters()
        }
        output, bias = torch.func.functional_call(
            self.impl, parameters, (hidden.to(torch.bfloat16), tokens_per_expert), strict=True
        )
        return output.to(hidden.dtype), bias
