from __future__ import annotations
from typing import Dict
import torch

def sample_box(d: int, n_interior: int, bounds: torch.Tensor, device) -> torch.Tensor:
    """Uniform interior samples in a box. bounds: [d,2] = [[min,max],...]."""
    u = torch.rand(n_interior, d, device=device)
    lo, hi = bounds[:, 0], bounds[:, 1]
    return lo + (hi - lo) * u

def sample_box_boundary(d: int, n_per_face: int, bounds: torch.Tensor, device) -> Dict[str, torch.Tensor]:
    """Return boundary points and outward normals, concatenated across faces."""
    xs = []
    ns = []
    lo, hi = bounds[:, 0], bounds[:, 1]
    for k in range(d):
        # lower face
        u = torch.rand(n_per_face, d, device=device)
        xL = lo + (hi - lo) * u
        xL[:, k] = lo[k]
        nL = torch.zeros_like(xL); nL[:, k] = -1.0
        xs.append(xL); ns.append(nL)
        # upper face
        u = torch.rand(n_per_face, d, device=device)
        xU = lo + (hi - lo) * u
        xU[:, k] = hi[k]
        nU = torch.zeros_like(xU); nU[:, k] = +1.0
        xs.append(xU); ns.append(nU)
    xb = torch.cat(xs, dim=0)
    n = torch.cat(ns, dim=0)
    return {"xb": xb, "n": n}

def sample_torus_pairs(n_per_edge: int, Lx: float = 2*3.1415926535, Ly: float = 2*3.1415926535, device=None):
    """Paired periodic samples for T^2: match (0,y) with (Lx,y) and (x,0) with (x,Ly)."""
    y = torch.rand(n_per_edge, 1, device=device) * Ly
    x = torch.rand(n_per_edge, 1, device=device) * Lx
    # x-face pairs
    xL = torch.cat([torch.zeros_like(y), y], dim=1)
    xR = torch.cat([torch.full_like(y, Lx), y], dim=1)
    # y-face pairs
    yB = torch.cat([x, torch.zeros_like(x)], dim=1)
    yT = torch.cat([x, torch.full_like(x, Ly)], dim=1)
    return {"xL": xL, "xR": xR, "yB": yB, "yT": yT}
