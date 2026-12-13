import torch
import matplotlib.pyplot as plt
from model import Transformer
from baselines import eval_set, zero_mse, ridge_mse
from data import N

torch.manual_seed(0)
model = Transformer()
x, y, _ = eval_set()
with torch.no_grad():
    pred = model(x, y)

print("first sequence, true y vs untrained pred:")
for i in range(6):
    print(f"  y_{i+1} = {y[0, i]:+.3f}   pred = {pred[0, i]:+.3f}")
print(f"pred: mean {pred.mean():+.3f}, std {pred.std():.3f}")
m, z = ((pred - y) ** 2).mean(0), zero_mse(x, y)
print(f"overall MSE: untrained {m.mean():.4f}, predict-0 {z.mean():.4f}")

pos = range(1, N + 1)
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
a.scatter(y[:500].flatten(), pred[:500].flatten(), s=2, alpha=0.3)
a.set(xlabel="true y", ylabel="untrained prediction", title="Untrained predictions vs truth")
b.plot(pos, z, "o-", label="predict 0")
b.plot(pos, ridge_mse(x, y), "o-", label="ridge (optimal)")
b.plot(pos, m, "o-", label="untrained transformer")
b.set(xlabel="position i", ylabel="MSE", yscale="log", title="Per-position MSE (10k eval seqs)")
b.legend()
fig.tight_layout()
fig.savefig("figures/untrained.png", dpi=150)
