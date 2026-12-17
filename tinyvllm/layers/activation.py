import torch
from torch import nn
import torch.nn.functional as F
from tinyvllm.utils.torch_compile import compile_if_enabled

@compile_if_enabled(dynamic=True)
def _silu_and_mul_compiled(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, -1)
    return F.silu(a) * b


class SiluAndMul(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _silu_and_mul_compiled(x)
