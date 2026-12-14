import torch
import numpy as np
import matplotlib.pyplot as plt
from model import Transformer
from data import sample
from baselines import eval_set, zero_mse, ridge_mse

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train(lr=1e-3, schedule="cosine", width=64, seed=0, steps=100_000, batch=64, eval_every=200, ckpt_every=2000, name="run"):
    xe, ye, _ = eval_set()
    xe, ye = xe.to(DEVICE), ye.to(DEVICE)
    torch.manual_seed(seed)
    model = Transformer(width=width).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    if schedule == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    else:
        sched = torch.optim.lr_scheduler.ConstantLR(opt, factor=1.0)
    log = {"step": [], "train": [], "eval": [], "eval_pos": []}
    for step in range(steps + 1):
        if step % eval_every == 0:
            with torch.no_grad():
                pos = ((model(xe, ye) - ye) ** 2).mean(0)
            log["step"].append(step); log["eval"].append(pos.mean().item()); log["eval_pos"].append(pos.cpu())
            print(f"[{DEVICE}] {name} step {step:6d}  train {loss.item() if step else float('nan'):.4f}  eval {pos.mean():.4f}", flush=True)
        if step % ckpt_every == 0:
            torch.save(model.state_dict(), f"checkpoints/{name}_step{step}.pt")
        x, y, _ = sample(batch, device=DEVICE)
        loss = ((model(x, y) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        log["train"].append(loss.detach())
    log["eval_pos"] = torch.stack(log["eval_pos"])
    log["train"] = torch.stack(log["train"]).cpu().tolist()
    torch.save(log, f"checkpoints/{name}_log.pt")
    return model, log


def plot(log, name, k=1000):
    xe, ye, _ = eval_set()
    z, r = zero_mse(xe, ye), ridge_mse(xe, ye)
    t = np.array(log["train"])
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(17, 4.8))

    for ax in (a, b):
        ax.plot(t, lw=0.3, alpha=0.4, color="C0", label="train loss per step (64 fresh seqs)")
        ax.axhline(z.mean(), color="gray", ls="--", label=f"predict 0 ({z.mean():.2f})")
        ax.axhline(r.mean(), color="C1", ls="--", label=f"ridge, optimal ({r.mean():.2f})")
        ax.set(xlabel="step", ylabel="MSE", ylim=(0, 1.5))
    a.plot(range(k - 1, len(t)), np.convolve(t, np.ones(k) / k, "valid"), color="C0", lw=2, label=f"train loss, avg of last {k} steps")
    a.set(xlim=(0, len(t)), title=f"Training loss (full run, final eval {log['eval'][-1]:.3f})")
    b.plot(log["step"], log["eval"], "ko-", ms=3, lw=1, label="eval loss (10k fixed seqs)")
    b.set(xlim=(0, 2000), title="Zoom: first 2000 steps (plateau, then drop)")
    a.legend(fontsize=8); b.legend(fontsize=8)

    pos = range(1, len(z) + 1)
    c.plot(pos, z, "o--", color="gray", label="predict 0")
    c.plot(pos, r, "o--", color="C1", label="ridge (optimal)")
    for s in [0, 200, 400, 1000, 10000, log["step"][-1]]:
        c.plot(pos, log["eval_pos"][log["step"].index(s)], "-", label=f"model @ step {s}")
    ticks = [0.01, 0.03, 0.1, 0.3, 1.0]
    c.set(xlabel="position i (predicting $y_i$ from $i-1$ examples)", ylabel="eval MSE (log scale)", yscale="log",
          title="Error at each position vs baselines")
    c.set_yticks(ticks, labels=[str(v) for v in ticks])
    c.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"figures/{name}.png", dpi=150)


if __name__ == "__main__":
    model, log = train(name="main")
    plot(log, "main")
