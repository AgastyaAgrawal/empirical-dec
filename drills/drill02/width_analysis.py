import numpy as np
import torch
import matplotlib.pyplot as plt
from baselines import eval_set, ridge_mse

WIDTHS, SEEDS = [16, 32, 64, 128], [0, 1]
params = {w: 24 * w**2 + 67 * w + 1 for w in WIDTHS}
xe, ye, _ = eval_set()
L_ridge = ridge_mse(xe, ye).mean().item()
logs = {(w, s): torch.load(f"checkpoints/w{w}_s{s}_log.pt") for w in WIDTHS for s in SEEDS}
q = {k: np.log(log["eval"][-1] / L_ridge) for k, log in logs.items()}  # log(L / L_ridge)

print(f"ridge (optimal) loss: {L_ridge:.4f}")
print("width  params   seed  final loss  q = log(L/L_ridge)")
for (w, s), v in q.items():
    print(f"{w:5d}  {params[w]:7d}  {s:4d}  {logs[(w, s)]['eval'][-1]:.4f}      {v:.4f}")

X = np.log([params[w] for w, s in q]); Y = np.log(list(q.values()))
(slope, icpt), cov = np.polyfit(X, Y, 1, cov=True)
print(f"\nfit on all 8 points: log q = {icpt:.2f} + ({slope:.3f}) log P   slope SE {np.sqrt(cov[0, 0]):.3f}")
for s in SEEDS:
    m = np.polyfit(np.log([params[w] for w in WIDTHS]), np.log([q[(w, s)] for w in WIDTHS]), 1)[0]
    print(f"  seed {s} only: slope {m:.3f}")

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8))
for s, mk in zip(SEEDS, "os"):
    a.scatter([params[w] for w in WIDTHS], [q[(w, s)] for w in WIDTHS], marker=mk, s=40, label=f"seed {s}")
P = np.geomspace(min(params.values()) * 0.8, max(params.values()) * 1.25, 50)
a.plot(P, np.exp(icpt) * P**slope, "k--", label=f"fit: q ∝ P^({slope:.2f} ± {np.sqrt(cov[0, 0]):.2f})")
for w in WIDTHS:
    a.annotate(f"w={w}", (params[w], q[(w, 0)]), textcoords="offset points", xytext=(6, 6), fontsize=8)
a.set(xscale="log", yscale="log", xlabel="parameters P (log scale)", ylabel="q = log(L / L_ridge)  (log scale)",
      title="Error above optimal vs model size (final eval, 100k steps)")
a.legend()
for i, w in enumerate(WIDTHS):
    for s, ls in zip(SEEDS, ["-", ":"]):
        b.plot(logs[(w, s)]["step"], logs[(w, s)]["eval"], color=f"C{i}", ls=ls, lw=1, label=f"w={w}" if s == 0 else None)
b.axhline(L_ridge, color="k", ls="--", label=f"ridge, optimal ({L_ridge:.3f})")
b.set(ylim=(0.18, 0.40), xlabel="step", ylabel="eval MSE (10k fixed seqs)", title="Eval loss over training (solid seed 0, dotted seed 1)")
b.legend(fontsize=8)
fig.tight_layout()
fig.savefig("figures/width_scaling.png", dpi=150)
