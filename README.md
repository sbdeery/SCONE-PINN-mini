# SCONE-PINN Mini

A small PyTorch research prototype for solving SCONE Newton steps with physics-informed neural networks (PINNs), together with a compact end-to-end SCONE iteration loop. The repository focuses on low-dimensional manufactured problems used to test the numerical formulation.

## What is included

- PINN approximation of the Newton-step correction potential
- Dirichlet, Neumann, and periodic boundary-condition utilities
- Manufactured 1D and torus PDE checks
- A compact Gaussian-to-Gaussian SCONE iteration example
- CPU fallback when CUDA is unavailable

## Setup

```bash
git clone https://github.com/sbdeery/SCONE-PINN-mini.git
cd SCONE-PINN-mini

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The scripts default to `cuda:0`; when CUDA is unavailable, the device helper falls back to CPU.

## Manufactured torus PDE check

```bash
python -m scripts.eval_pinn_pde \
  --suite torus \
  --device cuda:0 \
  --adam 3000 \
  --colloc 6000
```

The script also exposes L-BFGS polishing, learning-rate scheduling, collocation resampling, network-width/depth, and boundary-weight options.

## One Newton step

```bash
python scripts/train_step.py \
  --exp 1d_advdiff \
  --domain box \
  --bounds "[0,1]" \
  --bc dirichlet \
  --colloc 4096 \
  --adam 5000 \
  --lbfgs 1 \
  --device cuda:0
```

The Newton-step script saves its trained potential under `artifacts/<run_id>/`.

## Compact SCONE loop

```bash
python scripts/run_scone.py \
  --exp gauss2gauss \
  --iters 6 \
  --domain box \
  --bounds "[-6,6]" \
  --bc neumann \
  --colloc 8192 \
  --adam 3000 \
  --lbfgs 1 \
  --device cuda:0
```

## Scope

This repository is a focused research prototype rather than a production PINN or PDE-solver package. Its purpose is to keep the SCONE/PINN numerical experiments small, inspectable, and easy to modify.
