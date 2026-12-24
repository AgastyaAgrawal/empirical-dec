import math
import os
import torch
import wandb
from baselines import eval_set
from llc import estimate_llc
from model import Transformer
from train import CKPT_DIR, DEVICE

RUNS, STEP = [(64, "w64_lr0.001_s0"), (128, "w128_lr0.001_s0")], 300_000
EPS = [1e-7, 3e-7, 1e-6, 3e-6, 1e-5]
SETTINGS = dict(gamma=100.0, steps=2000, burn=500, chains=8, batch=256)

if __name__ == "__main__":
    X, Y, _ = eval_set()
    X, Y = X.to(DEVICE), Y.to(DEVICE)
    nbeta = Y.shape[1] * len(X) / math.log(len(X))
    for width, name in RUNS:
        model = Transformer(width=width).to(DEVICE)
        model.load_state_dict(torch.load(f"{CKPT_DIR}/{name}/step{STEP}.pt", map_location=DEVICE))
        out_dir = f"{CKPT_DIR}/{name}/llc_step{STEP}"
        os.makedirs(out_dir, exist_ok=True)
        wandb.init(project="llc-width", id=f"llc_{name}_step{STEP}", name=f"llc_{name}_step{STEP}", job_type="llc", resume="allow",
                   config=dict(run=name, step=STEP, nbeta=nbeta, n=len(X), **SETTINGS))
        for eps in EPS:
            path = f"{out_dir}/eps{eps:g}.pt"
            if not os.path.exists(path):
                print(f"{name} eps {eps:.0e}: sampling...", flush=True)
                lam, trace, L0 = estimate_llc(model, X, Y, nbeta=nbeta, eps=eps, **SETTINGS)
                torch.save(dict(lam=lam.cpu(), trace=trace.cpu(), L0=L0, eps=eps, nbeta=nbeta, **SETTINGS), path)
                wandb.save(path, base_path=out_dir, policy="now")
            r = torch.load(path)
            print(f"{name} eps {eps:.0e}: lambda_hat {r['lam'].mean():8.1f} ± {r['lam'].std() / len(r['lam'])**0.5:6.1f}  "
                  f"(L0 {r['L0']:.4f}, trace start {r['trace'][0].mean():.4f} end {r['trace'][-1].mean():.4f})", flush=True)
        wandb.finish()
