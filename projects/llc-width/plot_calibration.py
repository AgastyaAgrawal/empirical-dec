import matplotlib.pyplot as plt
import torch
import wandb
from calibrate import RUNS, STEP, EPS

api = wandb.Api()
res = {}
for _, name in RUNS:
    run = api.run(f"{api.default_entity}/llc-width/llc_{name}_step{STEP}")
    for eps in EPS:
        run.file(f"eps{eps:g}.pt").download(root=f"checkpoints/{name}/llc_step{STEP}", replace=True)
        res[name, eps] = torch.load(f"checkpoints/{name}/llc_step{STEP}/eps{eps:g}.pt")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
for _, name in RUNS:
    lam = [res[name, e]["lam"] for e in EPS]
    ax.errorbar(EPS, [l.mean() for l in lam], yerr=[l.std() / len(l) ** 0.5 for l in lam], fmt="o-", capsize=3, label=name)
ax.set(xscale="log", xlabel="SGLD step size ε", ylabel="λ̂ (mean ± SEM over chains)",
       title=f"LLC estimate vs ε at step {STEP // 1000}k (nβ = {res[RUNS[0][1], EPS[0]]['nbeta']:.0f})")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/llc_vs_eps.png", dpi=150)

fig, axes = plt.subplots(len(RUNS), len(EPS), figsize=(4 * len(EPS), 3.2 * len(RUNS)), squeeze=False)
for i, (_, name) in enumerate(RUNS):
    for j, eps in enumerate(EPS):
        r, ax = res[name, eps], axes[i, j]
        ax.plot(r["trace"].numpy(), lw=0.5, alpha=0.6)
        ax.axhline(r["L0"], color="k", ls="--", lw=1, label="L(w*)")
        ax.axvline(r["burn"], color="gray", ls=":", lw=1, label="burn-in")
        ax.set(title=f"{name}, ε {eps:g}", xlabel="SGLD step", ylabel="minibatch MSE")
        ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig("figures/llc_traces.png", dpi=150)
