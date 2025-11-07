"""Score operator G and linearized operator L(q) with human-readable names.
We write phi, grad_phi, lap_phi for clarity. Shapes assume batch-first.
"""
from __future__ import annotations
import torch
from typing import Callable

@torch.no_grad()
def det_jacobian(x: torch.Tensor, U: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    """Compute |det grad U| at x via batched autograd jacobians (row-by-row)."""
    x = x.requires_grad_(True)
    y = U(x)
    d = x.shape[-1]
    J = []
    eye = torch.eye(d, device=x.device, dtype=x.dtype)
    for i in range(d):
        grad_outputs = eye[i].expand_as(y)
        (gi,) = torch.autograd.grad(y, x, grad_outputs=grad_outputs, retain_graph=True, create_graph=False)
        J.append(gi)
    J = torch.stack(J, dim=-2)  # [B,d,d]
    return torch.linalg.det(J).abs()

def score_operator_G(s_fun: Callable[[torch.Tensor], torch.Tensor],
                     U: Callable[[torch.Tensor], torch.Tensor]) -> Callable[[torch.Tensor], torch.Tensor]:
    """Local form of G(s,U) evaluated at x (no explicit U^{-1} here).
    G_loc(s,U)(x) = s(x) (grad U(x))^{-1} - grad log|det grad U|(x) (grad U(x))^{-1}
    """
    def G_loc(x: torch.Tensor) -> torch.Tensor:
        x = x.requires_grad_(True)
        y = U(x)
        d = x.shape[-1]
        # grad U
        J = []
        eye = torch.eye(d, device=x.device, dtype=x.dtype)
        for i in range(d):
            (gi,) = torch.autograd.grad(y, x, grad_outputs=eye[i].expand_as(y), retain_graph=True, create_graph=True)
            J.append(gi)
        J = torch.stack(J, dim=-2)  # [B,d,d]
        Jinv = torch.linalg.inv(J)
        # grad log|det grad U|
        logabsdet = torch.log(torch.clamp(torch.linalg.det(J).abs(), min=1e-12))
        (grad_logdet,) = torch.autograd.grad(logabsdet.sum(), x, create_graph=False)
        s = s_fun(x)
        out = (s - grad_logdet) @ Jinv.transpose(-1, -2)
        return out
    return G_loc

def L_of_q(q_fun: Callable[[torch.Tensor], torch.Tensor],
           x: torch.Tensor,
           v: torch.Tensor) -> torch.Tensor:
    """Apply L(q) v = (grad q) v + q · grad v + tr(grad^2 v).
    x: [B,d], v(x): [B,d]. Returns [B,d].

    IMPORTANT: x must be the SAME leaf used to build v (with requires_grad=True),
    otherwise higher-order autograd on v w.r.t. x will fail.
    """
    # Ensure x requires grad (but do NOT detach/clone — keep the original graph)
    if not x.requires_grad:
        x.requires_grad_(True)

    d = x.shape[-1]
    q = q_fun(x)  # [B,d]

    # (grad q) v : matrix-vector
    grad_q = []
    for j in range(d):
        (dqj_dx,) = torch.autograd.grad(q[..., j].sum(), x, retain_graph=True, create_graph=True)
        grad_q.append(dqj_dx)  # [B,d]
    grad_q = torch.stack(grad_q, dim=-2)  # [B,d,d]
    term1 = torch.einsum("bij, bj -> bi", grad_q, v)

    # q · grad v : directional derivative of v along q
    Jv = []
    for i in range(d):
        (dvi_dx,) = torch.autograd.grad(v[..., i].sum(), x, retain_graph=True, create_graph=True)
        Jv.append(dvi_dx)
    Jv = torch.stack(Jv, dim=-2)  # [B,d,d]
    term2 = torch.einsum("bi, bij -> bj", q, Jv)

    # tr(grad^2 v): laplacian of each component
    lap = []
    for i in range(d):
        (grad_vi,) = torch.autograd.grad(v[..., i].sum(), x, retain_graph=True, create_graph=True)
        li = 0.0
        for k in range(d):
            (d2,) = torch.autograd.grad(grad_vi[..., k].sum(), x, retain_graph=True, create_graph=False)
            li = li + d2[..., k]
        lap.append(li)
    lap = torch.stack(lap, dim=-1)  # [B,d]
    return term1 + term2 + lap
