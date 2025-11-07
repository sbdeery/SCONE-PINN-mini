from __future__ import annotations
import argparse, os
import torch
import numpy as np
from scone.utils import DeviceCfg, setup_device, ensure_dir, now_str
from scone.sampling import sample_box
from scone.bc import neumann_bc
from scone.iterate import SCONELoop
from scone.operators import score_operator_G

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', type=str, default='gauss2gauss')
    ap.add_argument('--iters', type=int, default=6)
    ap.add_argument('--domain', type=str, choices=['box'], default='box')
    ap.add_argument('--bounds', type=str, default='[-6,6]')
    ap.add_argument('--bc', type=str, choices=['dirichlet','neumann'], default='neumann')
    ap.add_argument('--colloc', type=int, default=8192)
    ap.add_argument('--adam', type=int, default=3000)
    ap.add_argument('--lbfgs', type=int, default=1)
    ap.add_argument('--device', type=str, default='cuda:0')
    ap.add_argument('--run_id', type=str, default=None)
    return ap.parse_args()

def score_gauss(m: float, s: float):
    def q(x):
        return -(x - m)/ (s*s)
    return q

def main():
    args = parse()
    dev = setup_device(DeviceCfg(device=args.device))
    torch.set_default_dtype(torch.float32)
    run_id = args.run_id or f"scone_{args.exp}_{now_str()}"
    out = os.path.join('artifacts', run_id); ensure_dir(out)

    if args.exp == 'gauss2gauss':
        d=1
        bounds = torch.tensor([[-6.0,6.0]], device=dev)
        x = sample_box(d, args.colloc, bounds, dev)
        p0 = score_gauss(0.0, 1.0)
        q = score_gauss(1.5, 2.0)  # target
        def G_local(p_fun, v_fun):
            U = (lambda z, v=v_fun: z + v(z))
            G = score_operator_G(p_fun, U)
            return G
        xb = torch.tensor([[-6.0],[6.0]], device=dev)
        n = torch.tensor([[-1.0],[+1.0]], device=dev)
        bc = neumann_bc(xb, n)
        loop = SCONELoop(d, q, dev)
        result = loop.run(p0, G_local, x, bc, iters=args.iters)
        print('logs:', result['logs'])

if __name__ == '__main__':
    main()
