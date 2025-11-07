from __future__ import annotations
from typing import Callable
import torch

@torch.no_grad()
def invert_Id_plus_v(x: torch.Tensor, v_fun: Callable[[torch.Tensor], torch.Tensor],
                     max_iter: int = 20, tol: float = 1e-8):
    """Solve y in y + v(y) = x via damped Newton. Returns (y, success)."""
    y = x - v_fun(x)  # good init when v is small
    for _ in range(max_iter):
        y.requires_grad_(True)
        F = y + v_fun(y) - x
        norm = F.norm(dim=-1)
        if (norm < tol).all():
            return y.detach(), True
        # J = I + dv/dy
        d = x.shape[-1]
        J_rows = []
        eye = torch.eye(d, device=x.device, dtype=x.dtype)
        for i in range(d):
            (gi,) = torch.autograd.grad(F[..., i].sum(), y, retain_graph=True, create_graph=False)
            J_rows.append(gi + eye[i])
        J = torch.stack(J_rows, dim=-2)
        step = torch.linalg.solve(J, F)
        alpha = 1.0
        for _ in range(8):
            y_try = (y - alpha * step).detach()
            Ft = y_try + v_fun(y_try) - x
            if Ft.norm(dim=-1).mean() < norm.mean():
                y = y_try
                break
            alpha *= 0.5
        else:
            y = (y - step).detach()
    return y.detach(), False
