import math
import os
import time
import torch
import wandb
from baselines import eval_set
from llc import estimate_llc
from model import Transformer
from train import CKPT_DIR, DEVICE, run_name

WIDTHS, STEP = [16, 32, 64, 128], 300_000
EPS = [1e-7, 3e-7, 1e-6, 3e-6, 1e-5]
GAMMAS = {16: [100.0, 30.0, 300.0], 32: [100.0], 64: [100.0], 128: [100.0, 30.0, 300.0]}
SETTINGS = dict(steps=2000, burn=500, chains=8, batch=256)


def result_path(eps, gamma):
    return f"llc_step{STEP}/eps{eps:g}_gamma{gamma:g}.pt"


if __name__ == "__main__":
    X, Y, _ = eval_set()
    X, Y = X.to(DEVICE), Y.to(DEVICE)
    nbeta = Y.shape[1] * len(X) / math.log(len(X))
    jobs = [(w, GAMMAS[w][0]) for w in WIDTHS] + [(w, g) for w in WIDTHS for g in GAMMAS[w][1:]]
    for i, (width, gamma) in enumerate(jobs):
        name = run_name(width, 1e-3, 0)
        model = Transformer(width=width).to(DEVICE)
        model.load_state_dict(torch.load(f"{CKPT_DIR}/{name}/step{STEP}.pt", map_location=DEVICE))
        run_dir = f"{CKPT_DIR}/{name}"
        os.makedirs(f"{run_dir}/llc_step{STEP}", exist_ok=True)
        wandb.init(project="llc-width", id=f"llc_{name}_step{STEP}", name=f"llc_{name}_step{STEP}", job_type="llc", resume="allow",
                   config=dict(run=name, step=STEP, nbeta=nbeta, n=len(X), **SETTINGS))
        for eps in EPS:
            rel = result_path(eps, gamma)
            path = f"{run_dir}/{rel}"
            if not os.path.exists(path):
                print(f"[job {i + 1}/{len(jobs)}] {name} gamma {gamma:g} eps {eps:.0e}: sampling...", flush=True)
                t = time.time()
                lam, trace, L0 = estimate_llc(model, X, Y, nbeta=nbeta, eps=eps, gamma=gamma, **SETTINGS)
                torch.save(dict(lam=lam.cpu(), trace=trace.cpu(), L0=L0, eps=eps, gamma=gamma, nbeta=nbeta, seconds=time.time() - t, **SETTINGS), path)
                wandb.save(path, base_path=run_dir, policy="now")
            r = torch.load(path)
            print(f"[job {i + 1}/{len(jobs)}] {name} gamma {gamma:g} eps {eps:.0e}: lambda_hat {r['lam'].mean():9.1f} ± {r['lam'].std() / len(r['lam'])**0.5:7.1f}"
                  f"  | L0 {r['L0']:.4f}, trace start {r['trace'][0].mean():.4f} end {r['trace'][-1].mean():.4f} | {r['seconds']:.0f}s", flush=True)
        wandb.finish()
