from __future__ import annotations
from typing import Callable, Dict, Any
import torch
from .newton_step import NewtonTrainer

class SCONELoop:
    def __init__(self, d: int, q_fun: Callable, device: torch.device):
        self.q_fun = q_fun
        self.d = d
        self.device = device

    def run(self,
            p_fun: Callable,               # current score p_n(x)
            G_local: Callable,             # (pn, Id+v) evaluator, returns new score at x
            interior_x: torch.Tensor,
            bc_dict: Dict[str, Any],
            iters: int = 4,
            damping_seq = (1.0, 0.7, 0.5)):
        x = interior_x
        p_n = p_fun
        T_acc = lambda y: y  # start with Id
        logs = []
        for n in range(iters):
            print(f"== SCONE step {n} ==")
            p_minus_q = lambda z: p_n(z) - self.q_fun(z)
            step = NewtonTrainer(self.d, self.q_fun, p_minus_q, self.device)
            _ = step.train(x, bc_dict, adam_steps=3000, adam_lr=2e-3, use_lbfgs=True)
            v_fun = lambda z: step.v_field(z)
            best_eta = None; best_err = None
            for eta in damping_seq:
                v_eta = lambda z, e=eta: e * v_fun(z)
                p_plus = lambda z: G_local(p_n, v_eta)(z)
                err = (p_plus(x) - self.q_fun(x)).pow(2).sum(-1).mean().sqrt()
                if (best_err is None) or (err < best_err):
                    best_err, best_eta = err, eta
            print(f"chosen eta={best_eta} with residual {float(best_err):.3e}")
            v_eta = lambda z, e=best_eta: e * v_fun(z)
            T_acc = (lambda T_old=T_acc, v=v_eta: (lambda y: T_old(y) + v(T_old(y))))()
            p_n = lambda z, p_old=p_n, v=v_eta: G_local(p_old, v)(z)
            logs.append({"step": n, "eta": float(best_eta), "residual": float(best_err)})
        return {"T": T_acc, "logs": logs}
