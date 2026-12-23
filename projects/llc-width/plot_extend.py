import matplotlib.pyplot as plt
import wandb
from baselines import eval_set, ridge_mse
from train import run_name

PAIRS = [(64, 3e-4), (64, 1e-3), (128, 3e-4), (128, 1e-3)]  # LR check at the long budget

api = wandb.Api()
xe, ye, _ = eval_set()
r = ridge_mse(xe, ye).mean()
hist = {(w, lr): api.run(f"{api.default_entity}/llc-width/{run_name(w, lr, 0)}").history(keys=["eval"], samples=100_000).set_index("_step")["eval"]
        for w, lr in PAIRS}
widths = sorted({w for w, _ in PAIRS})

fig, axes = plt.subplots(2, len(widths), figsize=(12, 8), sharex=True)
for col, width in enumerate(widths):
    a, b = axes[0, col], axes[1, col]
    for w, lr in PAIRS:
        if w == width:
            a.plot(hist[w, lr].index, hist[w, lr].values, lw=1, label=f"lr {lr:g}: last-10 mean {hist[w, lr].iloc[-10:].mean():.3f}")
    a.axhline(r, color="k", ls="--", label=f"ridge, optimal ({r:.3f})")
    a.set(title=f"width {width}", ylabel="eval MSE (10k fixed seqs)", yscale="log", ylim=(0.18, 0.5))
    a.legend(fontsize=8)
    gap = (hist[width, 1e-3] - hist[width, 3e-4]).dropna().rolling(10).mean()
    b.plot(gap.index, gap.values, color="C2", label="lr 1e-3 minus lr 3e-4 (rolling mean of 10 evals)")
    b.axhline(0.01, color="C3", ls="--", label="+0.01: above this, 1e-3 stops working")
    b.axhline(0, color="k", lw=0.5)
    b.set(xlabel="step", ylabel="eval MSE difference", ylim=(-0.03, 0.03))
    b.legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/extend.png", dpi=150)
