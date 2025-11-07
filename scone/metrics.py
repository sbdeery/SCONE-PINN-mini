from __future__ import annotations
import torch

def l2(a: torch.Tensor) -> torch.Tensor:
    return torch.sqrt((a**2).sum() / a.numel())

def rel_err(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.linalg.norm(a - b) / torch.clamp(torch.linalg.norm(b), min=1e-12)
