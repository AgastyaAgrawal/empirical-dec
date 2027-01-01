import json
import math
import os
import time
import torch
import wandb
from baselines import eval_set
from curvature import OUT as CURVATURE, STEP, TARGET_EK
from llc import estimate_llc
from model import Transformer
from train import CKPT_DIR, DEVICE, run_name

WIDTH, BURN_MULT, CHAINS, BATCH = 64, 5, 8, 256
JOBS = [(1000.0, 1.0), (300.0, 1.0), (1000.0, 0.5), (300.0, 0.5), (100.0, 1.0), (100.0, 0.5)]


def result_path(gamma, eps_factor):
    return f"pilot_step{STEP}/gamma{gamma:g}_epsx{eps_factor:g}.pt"


if __name__ == "__main__":
    X, Y, _ = eval_set()
    X, Y = X.to(DEVICE), Y.to(DEVICE)
    nbeta = Y.shape[1] * len(X) / math.log(len(X))
    h = json.load(open(CURVATURE))[str(WIDTH)]["h_max"]
    name = run_name(WIDTH, 1e-3, 0)
    run_dir = f"{CKPT_DIR}/{name}"
    os.makedirs(f"{run_dir}/pilot_step{STEP}", exist_ok=True)
    model = Transformer(width=WIDTH).to(DEVICE)
    model.load_state_dict(torch.load(f"{run_dir}/step{STEP}.pt", map_location=DEVICE))
    wandb.init(project="llc-width", id=f"llc_{name}_step{STEP}", name=f"llc_{name}_step{STEP}", job_type="llc", resume="allow")
    for i, (gamma, factor) in enumerate(JOBS):
        path = f"{run_dir}/{result_path(gamma, factor)}"
        eps = factor * TARGET_EK / (nbeta * h + gamma)
        burn = int(BURN_MULT * 2 / (eps * gamma))
        steps = 2 * burn
        if not os.path.exists(path):
            print(f"[job {i + 1}/{len(JOBS)}] {name} gamma {gamma:g} eps {eps:.2e} (x{factor:g}): burn-in {burn}, total {steps} steps", flush=True)
            t = time.time()
            lam, trace, L0 = estimate_llc(model, X, Y, nbeta=nbeta, eps=eps, gamma=gamma, steps=steps, burn=burn,
                                          chains=CHAINS, batch=BATCH, log_every=max(steps // 10, 1))
            torch.save(dict(lam=lam.cpu(), trace=trace.cpu(), L0=L0, eps=eps, eps_factor=factor, gamma=gamma, nbeta=nbeta,
                            h_max=h, burn=burn, steps=steps, chains=CHAINS, batch=BATCH, seconds=time.time() - t), path)
            wandb.save(path, base_path=run_dir, policy="now")
        r = torch.load(path)
        post = r["trace"][r["burn"]:]
        half = len(post) // 2
        print(f"[job {i + 1}/{len(JOBS)}] {name} gamma {gamma:g} eps {r['eps']:.2e}: lambda_hat {r['lam'].mean():.1f} ± {r['lam'].std() / len(r['lam'])**0.5:.1f}"
              f"  | post-burn-in mean loss 1st half {post[:half].mean():.4f}, 2nd half {post[half:].mean():.4f}, L0 {r['L0']:.4f} | {r['seconds'] / 60:.0f} min", flush=True)
    wandb.finish()
