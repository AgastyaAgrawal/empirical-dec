import sys
import torch
import matplotlib.pyplot as plt
from model import Transformer
from data import sample
from baselines import eval_set, zero_mse, ridge_mse

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train(lr=1e-3, width=64, seed=0, steps=100_000, batch=64, eval_every=200, ckpt_every=2000, name="run"):
    xe, ye, _ = eval_set()
    xe, ye = xe.to(DEVICE), ye.to(DEVICE)
    torch.manual_seed(seed)
    model = Transformer(width=width).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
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


def plot(log, name):
    xe, ye, _ = eval_set()
    z, r = zero_mse(xe, ye), ridge_mse(xe, ye)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))
    a.plot(range(1, len(log["train"]) + 1), log["train"], alpha=0.3, lw=0.5, label="train (batch of 64, fresh)")
    a.plot([s + 1 for s in log["step"]], log["eval"], "k-", label="eval (10k fixed seqs)")
    a.axhline(z.mean(), color="C0", ls="--", label="predict 0")
    a.axhline(r.mean(), color="C1", ls="--", label="ridge (optimal)")
    a.set(xlabel="step + 1", ylabel="MSE (avg over positions)", xscale="log", yscale="log", title="Training run")
    a.legend()
    pos = range(1, len(z) + 1)
    b.plot(pos, z, "o--", color="C0", label="predict 0")
    b.plot(pos, r, "o--", color="C1", label="ridge (optimal)")
    for s in [0, 200, 400, 1000, 10000, log["step"][-1]]:
        i = log["step"].index(s)
        b.plot(pos, log["eval_pos"][i], "-", label=f"model @ step {s}")
    b.set(xlabel="position i", ylabel="eval MSE", yscale="log", title="Per-position error during training")
    b.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"figures/{name}.png", dpi=150)


if __name__ == "__main__":
    model, log = train(name="main")
    plot(log, "main")
