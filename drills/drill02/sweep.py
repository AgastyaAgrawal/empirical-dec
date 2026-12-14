import os
import torch
import matplotlib.pyplot as plt
from train import train
from baselines import eval_set, zero_mse, ridge_mse

RUNS = {  # label: (checkpoint name, train kwargs); "main" is the existing 100k cosine run
    "lr 3e-4, cosine": ("lr3e-4_cosine", dict(lr=3e-4, schedule="cosine")),
    "lr 1e-3, cosine (main)": ("main", None),
    "lr 3e-3, cosine": ("lr3e-3_cosine", dict(lr=3e-3, schedule="cosine")),
    "lr 1e-3, constant": ("lr1e-3_constant", dict(lr=1e-3, schedule="constant")),
}


def plot(logs):
    xe, ye, _ = eval_set()
    z, r = zero_mse(xe, ye), ridge_mse(xe, ye)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(17, 4.8))
    for label, log in logs.items():
        for ax in (a, b):
            ax.plot(log["step"], log["eval"], lw=1.2, label=f"{label}: final {log['eval'][-1]:.3f}")
        c.plot(range(1, len(z) + 1), log["eval_pos"][-1] / r, "o-", ms=3, label=label)
    for ax in (a, b):
        ax.axhline(z.mean(), color="gray", ls="--", label=f"predict 0 ({z.mean():.2f})")
        ax.axhline(r.mean(), color="k", ls="--", label=f"ridge, optimal ({r.mean():.3f})")
        ax.set(xlabel="step", ylabel="eval MSE (10k fixed seqs)")
    a.set(ylim=(0, 1.2), title="LR sweep: eval loss (full scale)")
    b.set(ylim=(0.18, 0.32), title="Zoom on the end (y from 0.18)")
    c.axhline(1, color="k", ls="--", label="ridge (optimal)")
    c.set(xlabel="position i", ylabel="model MSE / ridge MSE", title="Final error relative to optimal, per position")
    a.legend(fontsize=7); c.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("figures/lr_sweep.png", dpi=150)


if __name__ == "__main__":
    for label, (name, kwargs) in RUNS.items():
        if kwargs and not os.path.exists(f"checkpoints/{name}_log.pt"):
            train(**kwargs, name=name)
    logs = {label: torch.load(f"checkpoints/{name}_log.pt") for label, (name, _) in RUNS.items()}
    for label, log in logs.items():
        print(f"{label:24s} final eval {log['eval'][-1]:.4f}")
    plot(logs)
