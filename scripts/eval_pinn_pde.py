from __future__ import annotations
import argparse
import torch
import numpy as np
from scone.utils import DeviceCfg, setup_device
from scone.pinn import PINNNewtonStep, grad_phi, make_torus_normalizer
from scone.sampling import sample_torus_pairs
from rich.progress import Progress

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument('--suite', type=str, default='torus', choices=['1d_dir','1d_neu','advdiff','box2d','torus','all'])
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--l', type=int, default=2)
    ap.add_argument('--A', type=float, default=1.0, help='Amplitude for manufactured solution')
    ap.add_argument('--q_const', type=str, default='0.4,0.0')
    ap.add_argument('--device', type=str, default='cuda:0')
    ap.add_argument('--adam', type=int, default=3000)
    ap.add_argument('--lbfgs', type=int, default=1, help='Use L-BFGS polish (1=yes,0=no)')
    ap.add_argument('--lbfgs_max_iter', type=int, default=100)
    ap.add_argument('--lbfgs_history_size', type=int, default=50)
    ap.add_argument('--tolerance_grad', type=float, default=1e-9)
    ap.add_argument('--tolerance_change', type=float, default=1e-11)
    ap.add_argument('--colloc', type=int, default=6000)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--alpha_bc', type=float, default=1.0)
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--depth', type=int, default=3)
    # Scheduler + resampling
    ap.add_argument('--scheduler', type=str, default='cosine', choices=['none','cosine','step'])
    ap.add_argument('--step_every', type=int, default=1000, help='StepLR step size (iters)')
    ap.add_argument('--gamma', type=float, default=0.5, help='StepLR decay')
    ap.add_argument('--resample_every', type=int, default=0, help='Resample collocation every N iters (0=off)')
    # Optional weight decay (can help with saturation)
    ap.add_argument('--wd', type=float, default=0.0)
    return ap.parse_args()

def constant_q(q_vec):
    q_vec_t = torch.tensor(q_vec)
    def q_fun(x):
        const = q_vec_t.to(x)
        return x * 0 + const.expand_as(x)
    return q_fun

def make_f_and_phi_star_torus(A, k, l, q):
    def phi_star(x):
        X, Y = x[...,0], x[...,1]
        return A * torch.cos(k*X) * torch.cos(l*Y)
    def f_fun(x):
        X, Y = x[...,0], x[...,1]
        lap = -A*(k*k + l*l)*torch.cos(k*X)*torch.cos(l*Y)
        drift = -A*(q[0]*k*torch.sin(k*X)*torch.cos(l*Y) + q[1]*l*torch.cos(k*X)*torch.sin(l*Y))
        return lap + drift
    def grad_phi_star(x):
        X, Y = x[...,0], x[...,1]
        gx = -A * k * torch.sin(k*X) * torch.cos(l*Y)
        gy = -A * l * torch.cos(k*X) * torch.sin(l*Y)
        return torch.stack([gx, gy], dim=-1)
    return phi_star, f_fun, grad_phi_star

def build_scheduler(opt, args):
    if args.scheduler == 'none':
        return None
    if args.scheduler == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.adam)
    if args.scheduler == 'step':
        return torch.optim.lr_scheduler.StepLR(opt, step_size=args.step_every, gamma=args.gamma)
    return None

def main():
    args = parse()
    dev = setup_device(DeviceCfg(device=args.device))
    torch.set_default_dtype(torch.float32)

    if args.suite in ('torus','all'):
        d=2
        q_vec = [float(s) for s in args.q_const.split(',')]
        q_fun = constant_q(q_vec)

        # === NEW: pass a torus normalizer so the MLP sees inputs in [-1,1]^2 ===
        model = PINNNewtonStep(d, hidden=args.width, depth=args.depth,
                               in_normalizer=make_torus_normalizer(d)).to(dev)

        N = args.colloc
        Lx = Ly = 2*np.pi

        # initial interior collocation
        x = torch.rand(N, d, device=dev)
        x[:,0]*=Lx; x[:,1]*=Ly

        phi_star, f_fun, grad_phi_star = make_f_and_phi_star_torus(A=args.A, k=args.k, l=args.l, q=q_vec)

        # RHS = grad f so that L(q) grad phi = grad f (vector residual = 0)
        def p_minus_q(x_in):
            x_in = x_in.detach().clone().requires_grad_(True)
            f = f_fun(x_in)
            (gf,) = torch.autograd.grad(f.sum(), x_in, create_graph=False)
            return gf

        pairs = sample_torus_pairs(n_per_edge=512, device=dev)
        bc_dict = {"type":"periodic",
                   "xL": pairs['xL'], "xR": pairs['xR'],
                   "yB": pairs['yB'], "yT": pairs['yT']}

        opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
        sched = build_scheduler(opt, args)

        with Progress() as progress:
            task = progress.add_task("[cyan]PDE Adam training", total=args.adam)
            for it in range(args.adam):
                if args.resample_every > 0 and (it % args.resample_every == 0) and it > 0:
                    x = torch.rand(N, d, device=dev)
                    x[:, 0] *= Lx; x[:, 1] *= Ly
                    pairs = sample_torus_pairs(n_per_edge=512, device=dev)
                    bc_dict = {"type":"periodic",
                               "xL": pairs['xL'], "xR": pairs['xR'],
                               "yB": pairs['yB'], "yT": pairs['yT']}

                opt.zero_grad(set_to_none=True)
                res = model.vector_residual(x, q_fun, p_minus_q)
                L_res = (res**2).sum(-1).mean()
                L_bc = model.boundary_penalty(bc_dict) * args.alpha_bc
                L = L_res + L_bc
                L.backward(); opt.step()
                if sched is not None:
                    sched.step()

                progress.update(task, advance=1)
                if (it+1) % 100 == 0:
                    lr_now = opt.param_groups[0]['lr']
                    progress.log(f"it={it+1} lr={lr_now:.2e} "
                                 f"L_res={float(L_res.detach()):.3e} "
                                 f"L_bc={float(L_bc.detach()):.3e} "
                                 f"L={float(L.detach()):.3e}")

        if args.lbfgs:
            print("[L-BFGS] polishing PDE residual ...")
            opt2 = torch.optim.LBFGS(
                model.parameters(),
                history_size=args.lbfgs_history_size,
                line_search_fn="strong_wolfe",
                max_iter=args.lbfgs_max_iter,
                tolerance_grad=args.tolerance_grad,
                tolerance_change=args.tolerance_change
            )
            def closure():
                opt2.zero_grad(set_to_none=True)
                res = model.vector_residual(x, q_fun, p_minus_q)
                L_res = (res**2).sum(-1).mean()
                L_bc = model.boundary_penalty(bc_dict) * args.alpha_bc
                L = L_res + L_bc
                L.backward()
                return L
            opt2.step(closure)

        # ----- Final readout + diagnostics -----
        res = model.vector_residual(x, q_fun, p_minus_q).detach()   # [N,2]
        rms = (res.pow(2).sum(-1).mean().sqrt()).item()

        x_eval = x.detach().clone().requires_grad_(True)
        f_eval = f_fun(x_eval)
        (grad_f_eval,) = torch.autograd.grad(f_eval.sum(), x_eval, create_graph=False)
        res_rms = (res.pow(2).sum(-1).mean().sqrt())
        gf_rms  = (grad_f_eval.pow(2).sum(-1).mean().sqrt())
        rel_res = (res_rms / (gf_rms + 1e-12)).item()

        v_pred, _ = grad_phi(model.phi, x_eval)    # IMPORTANT: call model.phi to include normalization
        v_star = grad_phi_star(x_eval).detach()
        num = ( (v_pred - v_star).pow(2).sum(-1).mean().sqrt() )
        den = ( v_star.pow(2).sum(-1).mean().sqrt() + 1e-12 )
        rel_grad_err = (num / den).item()

        print(f'PDE torus residual (RMS): {rms:.6f}')
        print(f'RelRes = ||L(q)grad_phi - grad f|| / ||grad f|| = {rel_res:.6e}')
        print(f'RelErr_grad_phi = ||grad_phi - grad_phi*|| / ||grad_phi*|| = {rel_grad_err:.6e}')

if __name__ == '__main__':
    main()
