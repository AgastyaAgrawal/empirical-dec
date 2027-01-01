import json
import math
import torch
import wandb
from torch.func import functional_call, grad, jvp
from baselines import eval_set
from model import Transformer
from train import CKPT_DIR, DEVICE, run_name

WIDTHS, STEP, ITERS, CHUNK, TARGET_EK = [16, 32, 64, 128], 300_000, 50, 2500, 0.4
OUT = f"{CKPT_DIR}/curvature_step{STEP}.json"


def top_hessian_eigenvalue(model, X, Y, iters, chunk):
    w = {k: v.detach() for k, v in model.named_parameters()}
    chunks = [(X[i:i + chunk], Y[i:i + chunk]) for i in range(0, len(X), chunk)]
    grads = [grad(lambda p, x=x, y=y: ((functional_call(model, p, (x, y)) - y) ** 2).mean()) for x, y in chunks]
    hvp = lambda v: {k: sum(jvp(g, (w,), (v,))[1][k] * len(x) / len(X) for g, (x, _) in zip(grads, chunks)) for k in w}
    v = {k: torch.randn_like(t) for k, t in w.items()}
    history = []
    for i in range(iters):
        norm = torch.sqrt(sum((t ** 2).sum() for t in v.values()))
        v = {k: t / norm for k, t in v.items()}
        hv = hvp(v)
        history.append(sum((hv[k] * v[k]).sum() for k in v).item())
        if (i + 1) % 10 == 0:
            print(f"  iter {i + 1}/{iters}: h_max estimate {history[-1]:.4f}", flush=True)
        v = hv
    return history


if __name__ == "__main__":
    X, Y, _ = eval_set()
    X, Y = X.to(DEVICE), Y.to(DEVICE)
    nbeta = Y.shape[1] * len(X) / math.log(len(X))
    results = {}
    for width in WIDTHS:
        name = run_name(width, 1e-3, 0)
        model = Transformer(width=width).to(DEVICE)
        model.load_state_dict(torch.load(f"{CKPT_DIR}/{name}/step{STEP}.pt", map_location=DEVICE))
        print(f"{name}: power iteration on the Hessian of the mean MSE (all {len(X)} eval sequences)", flush=True)
        history = top_hessian_eigenvalue(model, X, Y, ITERS, CHUNK)
        h = history[-1]
        eps = {g: TARGET_EK / (nbeta * h + g) for g in [1000.0, 300.0, 100.0]}
        results[width] = dict(name=name, h_max=h, history=history, nbeta=nbeta, eps_for_ek_0_4=eps)
        print(f"{name}: h_max {h:.4f}  k_max = nbeta*h_max {nbeta * h:.0f}  eps for eps*k_max = {TARGET_EK}: "
              + ", ".join(f"gamma {g:g} -> {e:.2e}" for g, e in eps.items()), flush=True)
    json.dump(results, open(OUT, "w"), indent=1)
    wandb.init(project="llc-width", id=f"curvature_step{STEP}", name=f"curvature_step{STEP}", job_type="llc", resume="allow")
    wandb.save(OUT, base_path=CKPT_DIR, policy="now")
    wandb.finish()
