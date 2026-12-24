import matplotlib.pyplot as plt
import torch
import wandb
from baselines import eval_set, zero_mse, ridge_mse
from extend import RUNS
from train import load_log, run_name

api = wandb.Api()
xe, ye, _ = eval_set()
z, r = zero_mse(xe, ye), ridge_mse(xe, ye)
pos = range(1, len(r) + 1)

fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8))
a.plot(pos, z, "o--", color="gray", ms=3, label="predict 0")
a.plot(pos, r, "o--", color="k", ms=3, label="ridge (optimal)")
for w, lr in RUNS:
    log = load_log(run_name(w, lr, 0), api)
    final = torch.stack(log["eval_pos"][-10:]).mean(0)
    label = f"w{w}, lr {lr:g} (step {log['step'][-1] // 1000}k, last 10 evals)"
    a.plot(pos, final, "o-", ms=3, label=label)
    b.plot(pos, final / r, "o-", ms=3, label=label)
a.set(xlabel="position i (predicting $y_i$ from $i-1$ examples)", ylabel="eval MSE (log scale)", yscale="log",
      title="Error at each position vs baselines")
b.axhline(1, color="k", ls="--", label="ridge (optimal)")
b.set(xlabel="position i", ylabel="model MSE / ridge MSE", title="Error relative to optimal, per position")
a.legend(fontsize=7); b.legend(fontsize=7)
fig.tight_layout()
fig.savefig("figures/positions.png", dpi=150)
