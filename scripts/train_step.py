from __future__ import annotations
import argparse, os, ast
import torch
import numpy as np
from scone.utils import DeviceCfg, setup_device, ensure_dir, now_str
from scone.sampling import sample_box
from scone.bc import dirichlet_bc, neumann_bc
from scone.newton_step import NewtonTrainer

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', type=str, default='1d_advdiff')
    ap.add_argument('--domain', type=str, choices=['box','torus'], default='box')
    ap.add_argument('--bounds', type=str, default='[0,1]')
    ap.add_argument('--bc', type=str, choices=['dirichlet','neumann','periodic'], default='dirichlet')
    ap.add_argument('--colloc', type=int, default=4096)
    ap.add_argument('--adam', type=int, default=5000)
    ap.add_argument('--lbfgs', type=int, default=1)
    ap.add_argument('--lbfgs_max_iter', type=int, default=200)
    ap.add_argument('--lbfgs_history_size', type=int, default=50)
    ap.add_argument('--tolerance_grad', type=float, default=1e-9)
    ap.add_argument('--tolerance_change', type=float, default=1e-11)
    ap.add_argument('--device', type=str, default='cuda:0')
    ap.add_argument('--run_id', type=str, default=None)
    ap.add_argument('--log_every', type=int, default=200)
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--depth', type=int, default=3)
    # Scheduler + resampling
    ap.add_argument('--scheduler', type=str, default='cosine', choices=['none','cosine','step'])
    ap.add_argument('--step_every', type=int, default=1000)
    ap.add_argument('--gamma', type=float, default=0.5)
    ap.add_argument('--resample_every', type=int, default=0)
    return ap.parse_args()

def q_advdiff_const(c: float):
    def q(x):
        const = x.new_tensor([c])
        return x * 0 + const.expand_as(x)
    return q

def p_minus_q_advdiff_example(c: float):
    def pmq(x):
        x = x.detach().clone().requires_grad_(True)
        f = (-(np.pi**2) * torch.sin(np.pi*x.squeeze(-1)) + c * (np.pi) * torch.cos(np.pi*x.squeeze(-1)))
        (gf,) = torch.autograd.grad(f.sum(), x, create_graph=False)
        return gf
    return pmq

def main():
    args = parse()
    dev = setup_device(DeviceCfg(device=args.device))
    torch.set_default_dtype(torch.float32)
    run_id = args.run_id or f"step_{args.exp}_{now_str()}"
    out = os.path.join('artifacts', run_id); ensure_dir(out)

    if args.exp == '1d_advdiff':
        d=1
        bounds_list = ast.literal_eval(args.bounds)
        if isinstance(bounds_list[0], (int, float)):
            bounds = torch.tensor([[float(bounds_list[0]), float(bounds_list[1])]], device=dev)
        else:
            bounds = torch.tensor(bounds_list, device=dev, dtype=torch.float32)

        def resample_box():
            return sample_box(d, args.colloc, bounds, dev)

        x = resample_box()
        q = q_advdiff_const(0.4)
        pmq = p_minus_q_advdiff_example(0.4)

        if args.bc == 'dirichlet':
            xb = torch.tensor([[bounds[0,0]],[bounds[0,1]]], device=dev)
            bc_dict = dirichlet_bc(xb)
        else:
            xb = torch.tensor([[bounds[0,0]],[bounds[0,1]]], device=dev)
            n = torch.tensor([[-1.0],[+1.0]], device=dev)
            bc_dict = neumann_bc(xb, n)

        trainer = NewtonTrainer(d, q, pmq, dev, hidden=args.width, depth=args.depth)
        logs = trainer.train(
            x, bc_dict,
            adam_steps=args.adam,
            use_lbfgs=bool(args.lbfgs),
            lbfgs_max_iter=args.lbfgs_max_iter,
            lbfgs_history_size=args.lbfgs_history_size,
            tolerance_grad=args.tolerance_grad,
            tolerance_change=args.tolerance_change,
            log_every=args.log_every,
            scheduler=args.scheduler,
            step_every=args.step_every,
            gamma=args.gamma,
            resample_every=args.resample_every,
            resample_fn=resample_box,
        )
        torch.save(trainer.model.state_dict(), os.path.join(out,'phi.pt'))
        print('Saved model to', out)

if __name__ == '__main__':
    main()
