import sys
import torch
import matplotlib.pyplot as plt
from baselines import eval_set, zero_mse, ridge_mse

name = sys.argv[1] if len(sys.argv) > 1 else "lr1e-3_constant"
log = torch.load(f"checkpoints/{name}_log.pt")
m = log["eval_pos"][-1]
xe, ye, _ = eval_set()
z, r = zero_mse(xe, ye), ridge_mse(xe, ye)

print(f"{name}, step {log['step'][-1]}: model {m.mean():.4f}, ridge {r.mean():.4f}, predict-0 {z.mean():.4f}")
print("pos   model   ridge  predict0  model/ridge  gap closed")
for i in range(len(m)):
    closed = (z[i] - m[i]) / (z[i] - r[i]) if i else float("nan")
    print(f"{i+1:3d}  {m[i]:.4f}  {r[i]:.4f}  {z[i]:.4f}  {m[i]/r[i]:10.2f}  {closed:9.1%}")

pos = range(1, len(m) + 1)
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.5))
a.plot(pos, z, "o--", color="gray", label="predict 0 (learned nothing)")
a.plot(pos, r, "o--", color="C1", label="ridge (optimal)")
a.plot(pos, m, "o-", color="C0", label=f"trained model ({name})")
ticks = [0.01, 0.03, 0.1, 0.3, 1.0]
a.set(xlabel="position i (predicting $y_i$ from $i-1$ examples)", ylabel="eval MSE (log scale)", yscale="log",
      title="Final model vs baselines, per position")
a.set_yticks(ticks, labels=[str(v) for v in ticks])
a.legend()
b.plot(pos, m / r, "o-", color="C0")
b.axhline(1, color="C1", ls="--", label="ridge (optimal) = 1")
b.set(xlabel="position i", ylabel="model MSE / ridge MSE", ylim=(0.9, None), title="How far from optimal, per position")
b.legend()
fig.tight_layout()
fig.savefig(sys.argv[2] if len(sys.argv) > 2 else "figures/evaluation.png", dpi=150)
