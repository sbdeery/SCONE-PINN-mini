from __future__ import annotations
from typing import Callable, Dict, Any, Tuple
import torch
import torch.nn as nn

# ---------- tiny MLP for scalar phi(x) ----------
class MLP(nn.Module):
    def __init__(self, d_in: int, d_hidden: int = 64, depth: int = 3):
        super().__init__()
        layers = []
        last = d_in
        for _ in range(depth):
            lin = nn.Linear(last, d_hidden)
            layers += [lin, nn.Tanh()]
            last = d_hidden
        self.backbone = nn.Sequential(*layers)
        self.out = nn.Linear(last, 1)
        self.reset_parameters()

    def reset_parameters(self):
        # Xavier with tanh gain keeps activations in the linear part of tanh
        gain = nn.init.calculate_gain('tanh')
        for m in self.backbone:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=gain)
                nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(x)
        return self.out(h).squeeze(-1)  # scalar phi


# ---------- normalization helpers ----------
def make_torus_normalizer(d: int) -> Callable[[torch.Tensor], torch.Tensor]:
    # Map [0,2*pi]^d  --> [-1,1]^d  by (x - pi) / pi
    def norm(x: torch.Tensor) -> torch.Tensor:
        pi = torch.pi
        return (x - pi) / pi
    return norm

def make_box_normalizer(bounds: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    # bounds: [d,2] tensor [[lo, hi], ...]
    centers = bounds.mean(-1)        # [d]
    half = 0.5 * (bounds[:,1] - bounds[:,0] + 1e-12)  # [d]
    def norm(x: torch.Tensor) -> torch.Tensor:
        return (x - centers) / half
    return norm

def identity_normalizer(x: torch.Tensor) -> torch.Tensor:
    return x


# ---------- differential ops ----------
def grad_phi(model: nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # build grad phi (v) with x as a leaf so autograd can take higher grads
    x_leaf = x.detach().clone().requires_grad_(True)
    phi = model(x_leaf)
    (g,) = torch.autograd.grad(phi.sum(), x_leaf, create_graph=True)
    return g, x_leaf


# ---------- L(q)·v operator ----------
def L_of_q(q_fun: Callable[[torch.Tensor], torch.Tensor],
           x_leaf: torch.Tensor,
           v: torch.Tensor) -> torch.Tensor:
    """
    Compute L(q) v = (∇q) v + q · ∇v + ∇(tr ∇v).
    Here v = ∇phi, so tr ∇v = Δphi.
    Shapes: x_leaf [N,d] (leaf, requires_grad), v [N,d]; returns [N,d].
    """
    N, d = x_leaf.shape
    q = q_fun(x_leaf)  # [N,d], graph-connected to x_leaf

    # (∇q) v  — matrix-vector applied pointwise
    A_v = torch.zeros_like(v)
    for j in range(d):
        (dqj_dx,) = torch.autograd.grad(
            q[..., j].sum(), x_leaf, retain_graph=True, create_graph=True
        )  # [N,d]
        A_v = A_v + dqj_dx * v[..., j:j+1]  # broadcast v_j

    # q · ∇v — directional derivative of each v_i along q
    dot_q_grad_v = torch.zeros_like(v)
    for i in range(d):
        (dvi_dx,) = torch.autograd.grad(
            v[..., i].sum(), x_leaf, retain_graph=True, create_graph=True
        )  # [N,d] = grad of v_i wrt x
        dot_q_grad_v[..., i] = (dvi_dx * q).sum(-1)  # scalar (q · ∇) v_i

    # ∇(tr ∇v) — grad of divergence of v (which equals grad Laplacian of phi)
    # First compute trace = sum_i ∂ v_i / ∂ x_i
    trace = 0.0
    for i in range(d):
        (dvi_dx,) = torch.autograd.grad(
            v[..., i].sum(), x_leaf, retain_graph=True, create_graph=True
        )
        trace = trace + dvi_dx[..., i]
    (grad_trace,) = torch.autograd.grad(trace.sum(), x_leaf, create_graph=True)

    return A_v + dot_q_grad_v + grad_trace


# ---------- PINN wrapper for Newton step ----------
class PINNNewtonStep(nn.Module):
    def __init__(self,
                 d: int,
                 hidden: int = 64,
                 depth: int = 3,
                 in_normalizer: Callable[[torch.Tensor], torch.Tensor] = identity_normalizer):
        super().__init__()
        self.in_norm = in_normalizer
        self.model = MLP(d, hidden, depth)

    def phi(self, x: torch.Tensor) -> torch.Tensor:
        x_n = self.in_norm(x)
        return self.model(x_n)

    def vector_residual(self,
                        x: torch.Tensor,
                        q_fun: Callable[[torch.Tensor], torch.Tensor],
                        p_minus_q: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        # Build v = grad phi with leaf x so we can take higher grads
        x_leaf = x.detach().clone().requires_grad_(True)
        phi_vals = self.phi(x_leaf)                               # uses normalization
        (v,) = torch.autograd.grad(phi_vals.sum(), x_leaf, create_graph=True)  # v = grad phi
        Lqv = L_of_q(q_fun, x_leaf, v)
        rhs = p_minus_q(x_leaf)                                    # grad f
        return Lqv - rhs

    def boundary_penalty(self, bc_dict: Dict[str, Any]) -> torch.Tensor:
        """
        Periodic torus: match phi and grad across paired faces.
        bc_dict keys:
          type='periodic', xL,xR,yB,yT: each [M,2]
        """
        if bc_dict.get("type","") != "periodic":
            return torch.tensor(0.0, device=next(self.parameters()).device)

        xL = bc_dict["xL"].detach().clone().requires_grad_(True)
        xR = bc_dict["xR"].detach().clone().requires_grad_(True)
        yB = bc_dict["yB"].detach().clone().requires_grad_(True)
        yT = bc_dict["yT"].detach().clone().requires_grad_(True)

        phi_xL = self.phi(xL); phi_xR = self.phi(xR)
        phi_yB = self.phi(yB); phi_yT = self.phi(yT)

        (gL,) = torch.autograd.grad(phi_xL.sum(), xL, create_graph=True)
        (gR,) = torch.autograd.grad(phi_xR.sum(), xR, create_graph=True)
        (gB,) = torch.autograd.grad(phi_yB.sum(), yB, create_graph=True)
        (gT,) = torch.autograd.grad(phi_yT.sum(), yT, create_graph=True)

        val_mis = (phi_xL - phi_xR).pow(2).mean() + (phi_yB - phi_yT).pow(2).mean()
        grad_mis = (gL - gR).pow(2).mean() + (gB - gT).pow(2).mean()
        return val_mis + grad_mis
