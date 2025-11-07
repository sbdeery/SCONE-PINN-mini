from __future__ import annotations
from typing import Dict, Any
import torch

def dirichlet_bc(xb: torch.Tensor) -> Dict[str, Any]:
    return {"type": "dirichlet", "xb": xb}

def neumann_bc(xb: torch.Tensor, n: torch.Tensor) -> Dict[str, Any]:
    return {"type": "neumann", "xb": xb, "n": n}

def periodic_bc(xL: torch.Tensor, xR: torch.Tensor) -> Dict[str, Any]:
    return {"type": "periodic", "xL": xL, "xR": xR}
