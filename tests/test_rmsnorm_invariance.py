"""Numerical verification of Layer-0 RMSNorm scale invariance (Act 2 negative result)."""

from __future__ import annotations

import pytest
import torch


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Standard Qwen2/Llama RMSNorm: x / sqrt(mean(x^2) + eps) * weight."""
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(variance + eps) * weight


@pytest.mark.parametrize("gamma", [0.5, 0.7, 0.85])
def test_rmsnorm_erases_gamma_scaling_qwen2_eps(gamma: float) -> None:
    torch.manual_seed(42)
    hidden_dim = 1536  # DeepSeek-R1-Distill-Qwen-1.5B hidden size
    v = torch.randn(4, 1, hidden_dim, dtype=torch.float32)
    g = torch.ones(hidden_dim, dtype=torch.float32)

    y_unscaled = rmsnorm(v, g, eps=1e-6)
    y_scaled = rmsnorm(gamma * v, g, eps=1e-6)

    max_diff = (y_scaled - y_unscaled).abs().max().item()
    assert max_diff < 1e-5


@pytest.mark.parametrize("gamma", [0.5, 0.7, 0.85])
@pytest.mark.parametrize("repeat_n", [2, 3, 4, 5])
def test_rmsnorm_erases_multi_repeat_scaling(gamma: float, repeat_n: int) -> None:
    torch.manual_seed(42)
    hidden_dim = 1536
    v = torch.randn(4, 1, hidden_dim, dtype=torch.float32)
    g = torch.ones(hidden_dim, dtype=torch.float32)

    c = gamma ** (repeat_n - 1)
    y_unscaled = rmsnorm(v, g, eps=1e-8)
    y_scaled = rmsnorm(c * v, g, eps=1e-8)

    max_diff = (y_scaled - y_unscaled).abs().max().item()
    assert max_diff < 1e-5
