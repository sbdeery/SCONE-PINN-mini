# SCONE-PINN mini-repo

This repo implements one SCONE Newton step with a PINN and a full SCONE loop.
It matches the notation in the SCONE paper and Overleaf write-up. In code, we use ASCII names:
`phi`, `grad_phi`, `lap_phi`.

## Quick start (WSL2, CUDA)

```bash
cd \\wsl.localhost\Ubuntu\home\sbdeery\research\scone-pinn-mini
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=$PWD
```

### Sanity: show GPU
```bash
python - <<'PY'
import torch; print('device_count=', torch.cuda.device_count());
print('name=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
PY
```

### Analytic PDE (manufactured solutions)
```bash
python -m scripts.eval_pinn_pde --suite torus --device cuda:0   --lr 1e-3 --adam 6000   --lbfgs 1 --lbfgs_max_iter 3000   --lbfgs_history_size 100 --tolerance_grad 1e-9 --tolerance_change 1e-11   --colloc 30000 --alpha_bc 3.0 --A 0.5 --k 3 --l 2   --width 64 --depth 3   --scheduler cosine --resample_every 200   --wd 0.0
```

### One Newton step, then full SCONE
```bash
python scripts/train_step.py --exp 1d_advdiff --domain box --bounds "[0,1]"   --bc dirichlet --colloc 4096 --adam 5000 --lbfgs 1 --device cuda:0

python scripts/run_scone.py --exp gauss2gauss --iters 6 --domain box --bounds "[-6,6]"   --bc neumann --colloc 8192 --adam 3000 --lbfgs 1 --device cuda:0
```

Artifacts land in `artifacts/<run_id>/` with models, losses, and plots.
