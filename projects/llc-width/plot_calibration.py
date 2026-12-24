import matplotlib.pyplot as plt
import torch
import wandb
from calibrate import WIDTHS, STEP, EPS, GAMMAS, result_path
from train import run_name

api = wandb.Api()
res = {}
for w in WIDTHS:
    name = run_name(w, 1e-3, 0)
    run = api.run(f"{api.default_entity}/llc-width/llc_{name}_step{STEP}")
    for g in GAMMAS[w]:
        for eps in EPS:
            run.file(result_path(eps, g)).download(root=f"checkpoints/{name}", replace=True)
            res[w, g, eps] = torch.load(f"checkpoints/{name}/{result_path(eps, g)}")

sem = lambda l: l.std() / len(l) ** 0.5
fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
for w in WIDTHS:
    lam = [res[w, 100.0, e]["lam"] for e in EPS]
    axes[0].errorbar(EPS, [l.mean() for l in lam], yerr=[sem(l) for l in lam], fmt="o-", capsize=3, label=f"w{w}")
axes[0].set(xscale="log", xlabel="SGLD step size ε", ylabel="λ̂ (mean ± SEM, 8 chains)", title=f"All widths, γ = 100 (nβ = {res[16, 100.0, EPS[0]]['nbeta']:.0f})")
for ax, w in zip(axes[1:], [16, 128]):
    for g in GAMMAS[w]:
        lam = [res[w, g, e]["lam"] for e in EPS]
        ax.errorbar(EPS, [l.mean() for l in lam], yerr=[sem(l) for l in lam], fmt="o-", capsize=3, label=f"γ = {g:g}")
    ax.set(xscale="log", xlabel="SGLD step size ε", ylabel="λ̂", title=f"w{w}: leash check")
for ax in axes:
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/llc_vs_eps.png", dpi=150)

fig, axes = plt.subplots(len(WIDTHS), len(EPS), figsize=(4 * len(EPS), 3.2 * len(WIDTHS)), squeeze=False)
for i, w in enumerate(WIDTHS):
    for j, eps in enumerate(EPS):
        r, ax = res[w, 100.0, eps], axes[i, j]
        ax.plot(r["trace"].numpy(), lw=0.5, alpha=0.6)
        ax.axhline(r["L0"], color="k", ls="--", lw=1, label="L(w*) on all 10k seqs")
        ax.axvline(r["burn"], color="gray", ls=":", lw=1, label="end of burn-in")
        ax.set(title=f"w{w}, γ 100, ε {eps:g}", xlabel="SGLD step", ylabel="minibatch MSE")
        ax.legend(fontsize=6)
fig.tight_layout()
fig.savefig("figures/llc_traces.png", dpi=150)
