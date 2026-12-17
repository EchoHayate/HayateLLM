import torch
from torch import nn
from tinyvllm.utils.torch_compile import compile_if_enabled
# x_normalized = (x / sqrt(mean(x²) + ε)) * γ   (✔)
# RMSNorm: x / (sum(x_i^2) + epsilon) * gamma  (❌)
# epsilon：一个极小值（如 1e-6），防止分母为 0；
# γ（weight）：可学习的缩放参数（初始为 1），用于恢复特征的表达能力（避免归一化后特征被 “抹平”）
@compile_if_enabled(dynamic=True)
def _rms_forward_compiled(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    origin_dtype = x.dtype
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    return xf.to(origin_dtype) * weight


@compile_if_enabled(dynamic=True)
def _add_rms_forward_compiled(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    origin_dtype = x.dtype
    xf = x.to(torch.float32) + residual.to(torch.float32)
    new_residual = xf.to(origin_dtype)
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    return xf.to(origin_dtype) * weight, new_residual


class RMSNorm(nn.Module):
# LayerNorm 计算的是 “均值中心化 + 方差缩放”（(x - mean)/sqrt(var + ε) * γ + β）；
# RMSNorm 跳过了 “均值中心化”，只做 “均方根缩放”（x / sqrt(mean(x²) + ε) * γ）。
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def rms_forward(
        self,
        x: torch.Tensor                     # [batch_size, seq_len, hidden_size]
        ) -> torch.Tensor:
        return _rms_forward_compiled(x, self.weight, self.eps)

    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _add_rms_forward_compiled(x, residual, self.weight, self.eps)

    def forward(self,
        x: torch.Tensor, 
        residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.rms_forward(x)
        else:
            return self.add_rms_forward(x, residual)


