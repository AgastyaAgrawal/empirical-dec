import torch
import matplotlib.pyplot as plt
from model import Transformer
from baselines import eval_set, ridge_sq_err

model = Transformer()
model.load_state_dict(torch.load("checkpoints/main_step100000.pt", map_location="cpu"))
x, y, w = eval_set()
with torch.no_grad():
    m = ((model(x, y) - y) ** 2).mean(1)
r = ridge_sq_err(x, y).mean(1)
w2 = (w**2).sum(1)

print(f"per-sequence MSE (mean over its 16 pairs), 10k eval seqs:")
for nm, v in [("model", m), ("ridge", r)]:
    q = torch.quantile(v, torch.tensor([0.1, 0.5, 0.9]))
    print(f"  {nm}: mean {v.mean():.3f}, std {v.std():.3f}, 10/50/90% {q[0]:.3f} / {q[1]:.3f} / {q[2]:.3f}")
print(f"expected spread of a 64-seq batch average: std/sqrt(64) = {m.std() / 8:.3f}")

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))
bins = torch.logspace(-2.5, 1, 60)
a.hist(m, bins=bins, alpha=0.6, label=f"model (mean {m.mean():.3f})")
a.hist(r, bins=bins, alpha=0.6, label=f"ridge, optimal (mean {r.mean():.3f})")
a.set(xscale="log", xlabel="per-sequence MSE (mean over its 16 pairs, log scale)", ylabel="number of sequences",
      title="Per-sequence error, final model (10k eval seqs)")
a.legend()
b.scatter(w2, m, s=2, alpha=0.3, label="model")
b.scatter(w2, r, s=2, alpha=0.3, label="ridge")
b.set(xlabel=r"$\|w\|^2$ of the sequence's rule", ylabel="per-sequence MSE", yscale="log",
      title="Sequences with a larger rule are harder")
b.legend(markerscale=5)
fig.tight_layout()
fig.savefig("figures/per_sequence.png", dpi=150)
