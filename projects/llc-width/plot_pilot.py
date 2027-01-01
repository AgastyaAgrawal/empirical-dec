import matplotlib.pyplot as plt
import torch
import wandb
from pilot import JOBS, STEP, WIDTH, result_path
from train import run_name

api = wandb.Api()
name = run_name(WIDTH, 1e-3, 0)
run = api.run(f"{api.default_entity}/llc-width/llc_{name}_step{STEP}")
have = {f.name for f in run.files()}
res = {}
for gamma, factor in JOBS:
    if result_path(gamma, factor) in have:
        run.file(result_path(gamma, factor)).download(root=f"checkpoints/{name}", replace=True)
        res[gamma, factor] = torch.load(f"checkpoints/{name}/{result_path(gamma, factor)}")

fig, (a, b) = plt.subplots(1, 2, figsize=(14, 4.8))
for (gamma, factor), r in res.items():
    t, burn = r["trace"], r["burn"]
    time = torch.arange(1, len(t) + 1) * r["eps"]
    style = dict(color=f"C{[1000.0, 300.0, 100.0].index(gamma)}", ls="-" if factor == 1.0 else "--")
    label = f"γ {gamma:g}, ε {r['eps']:.1e}" + (" (ε/2, 2× steps)" if factor != 1.0 else "")
    k = max(len(t) // 200, 1)
    smooth = t.mean(1)[:len(t) // k * k].view(-1, k).mean(1)
    a.plot(time[k - 1::k][:len(smooth)], smooth, lw=1, label=label, **style)
    a.axvline(burn * r["eps"], lw=0.5, **style)
    post = t[burn:]
    running = r["nbeta"] * (post.cumsum(0) / torch.arange(1, len(post) + 1).unsqueeze(1) - r["L0"])
    b.plot(time[burn:], running.mean(1), lw=1.2, label=f"{label}: final {r['lam'].mean():.1f} ± {r['lam'].std() / len(r['lam'])**0.5:.1f}", **style)
a.axhline(next(iter(res.values()))["L0"], color="k", ls=":", label="L(w*) (ridge optimum is 0.191)")
a.set(xlabel="SGLD time = ε × step", ylabel="minibatch MSE (mean over chains, smoothed)", title=f"w{WIDTH}: chain loss (vertical lines = end of burn-in)")
b.set(xlabel="SGLD time = ε × step", ylabel="running λ̂ (from end of burn-in)", title="Running λ̂: must level off; dashed should match solid")
a.legend(fontsize=7); b.legend(fontsize=7)
fig.tight_layout()
fig.savefig("figures/pilot.png", dpi=150)
