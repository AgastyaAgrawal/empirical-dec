import matplotlib.pyplot as plt
import wandb
from baselines import eval_set, ridge_mse
from lr_check import WIDTHS, LRS
from train import run_name

api = wandb.Api()
xe, ye, _ = eval_set()
r = ridge_mse(xe, ye).mean()

fig, axes = plt.subplots(1, len(WIDTHS), figsize=(20, 4.5), sharey=True)
for ax, width in zip(axes, WIDTHS):
    for lr in LRS:
        h = api.run(f"{api.default_entity}/llc-width/{run_name(width, lr, 0)}").history(keys=["eval"], samples=100_000)
        ax.plot(h["_step"], h["eval"], lw=1, label=f"lr {lr:g}: final {h['eval'].iloc[-1]:.3f}, last-10 mean {h['eval'].iloc[-10:].mean():.3f}")
    ax.axhline(r, color="k", ls="--", label=f"ridge, optimal ({r:.3f})")
    ax.set(xlabel="step", title=f"width {width}", yscale="log")
    ax.legend(fontsize=7)
axes[0].set(ylabel="eval MSE (10k fixed seqs)")
fig.tight_layout()
fig.savefig("figures/lr_check.png", dpi=150)
