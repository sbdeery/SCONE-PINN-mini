from __future__ import annotations
from typing import Callable, Dict, Any, Optional
import torch
from torch.optim import LBFGS, Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from .pinn import PINNNewtonStep, grad_phi

class NewtonTrainer:
    def __init__(self,
                 d: int,
                 q_fun: Callable,
                 p_minus_q: Callable,
                 device: torch.device,
                 hidden: int = 64,
                 depth: int = 3):
        self.model = PINNNewtonStep(d, hidden=hidden, depth=depth).to(device)
        self.q_fun = q_fun
        self.p_minus_q = p_minus_q
        self.device = device

    def _make_scheduler(self, opt: torch.optim.Optimizer, scheduler: str,
                        adam_steps: int, step_every: int, gamma: float):
        if scheduler == 'none':
            return None
        if scheduler == 'cosine':
            return CosineAnnealingLR(opt, T_max=adam_steps)
        if scheduler == 'step':
            return StepLR(opt, step_size=step_every, gamma=gamma)
        return None

    def train(self,
              interior_x: torch.Tensor,
              bc_dict: Dict[str, Any],
              adam_steps: int = 4000,
              adam_lr: float = 2e-3,
              use_lbfgs: bool = True,
              lbfgs_max_iter: int = 200,
              lbfgs_history_size: int = 50,
              tolerance_grad: float = 1e-9,
              tolerance_change: float = 1e-11,
              lam_reg: float = 1e-5,
              alpha_bc: float = 1.0,
              amp: bool = True,
              log_every: int = 200,
              scheduler: str = 'cosine',
              step_every: int = 1000,
              gamma: float = 0.5,
              resample_every: int = 0,
              resample_fn: Optional[Callable[[], torch.Tensor]] = None) -> Dict[str, float]:

        model = self.model
        opt = Adam(model.parameters(), lr=adam_lr)
        sched = self._make_scheduler(opt, scheduler, adam_steps, step_every, gamma)
        scaler = torch.cuda.amp.GradScaler(enabled=amp and (self.device.type == 'cuda'))

        def loss_batch(x_cur: torch.Tensor):
            res = model.vector_residual(x_cur, self.q_fun, self.p_minus_q)
            L_res = (res**2).sum(-1).mean()
            L_bc = model.boundary_penalty(bc_dict) * alpha_bc
            g, _ = grad_phi(model.model, x_cur)
            reg = (g**2).mean() * lam_reg
            return L_res + L_bc + reg, {"L_res": L_res.item(), "L_bc": L_bc.item(), "L_reg": reg.item()}

        model.train()
        last_log = {}
        x_cur = interior_x

        try:
            from rich.progress import Progress
            use_progress = True
        except Exception:
            use_progress = False

        if use_progress:
            progress = Progress(); progress.start()
            task = progress.add_task("[green]Newton Adam", total=adam_steps)

        for it in range(adam_steps):
            if resample_every > 0 and (it % resample_every == 0) and it > 0 and resample_fn is not None:
                x_cur = resample_fn()

            opt.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                with torch.cuda.amp.autocast():
                    total, last_log = loss_batch(x_cur)
                scaler.scale(total).backward()
                scaler.step(opt)
                scaler.update()
            else:
                total, last_log = loss_batch(x_cur)
                total.backward()
                opt.step()

            if sched is not None:
                sched.step()

            if use_progress:
                progress.update(task, advance=1)
                if (it+1) % log_every == 0:
                    lr_now = opt.param_groups[0]['lr']
                    progress.log(f"[Adam] it={it+1} lr={lr_now:.2e} total={float(total):.3e} "
                                 f"L_res={last_log['L_res']:.3e} L_bc={last_log['L_bc']:.3e}")
            else:
                if (it+1) % log_every == 0:
                    lr_now = opt.param_groups[0]['lr']
                    print(f"[Adam] it={it+1} lr={lr_now:.2e} total={float(total):.3e} "
                          f"L_res={last_log['L_res']:.3e} L_bc={last_log['L_bc']:.3e}")

        if use_progress:
            progress.stop()

        if use_lbfgs:
            print("[L-BFGS] polishing ...")
            opt2 = LBFGS(
                model.parameters(),
                history_size=lbfgs_history_size,
                line_search_fn="strong_wolfe",
                max_iter=lbfgs_max_iter,
                tolerance_grad=tolerance_grad,
                tolerance_change=tolerance_change
            )
            def closure():
                opt2.zero_grad(set_to_none=True)
                total, _ = loss_batch(x_cur)
                total.backward()
                return total
            opt2.step(closure)

        with torch.no_grad():
            res = self.model.vector_residual(x_cur, self.q_fun, self.p_minus_q)
            L_res = (res**2).sum(-1).mean().item()
        return {"L_res": L_res, **last_log}

    @torch.no_grad()
    def v_field(self, x: torch.Tensor) -> torch.Tensor:
        v, _ = grad_phi(self.model.model, x)
        return v
