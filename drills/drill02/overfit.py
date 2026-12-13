import torch
import matplotlib.pyplot as plt
from baselines import eval_set, zero_mse, ridge_mse
from model import Transformer
from data import sample

torch.manual_seed(0)
model = Transformer()
x, y, _ = sample(8)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

losses = []
for step in range(2000):
    pred = model(x, y)
    loss = ((pred - y) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    losses.append(loss.item())
    if step % 100 == 0:
        print(step, loss.item())
print("final", loss.item())

xe, ye, _ = eval_set()
with torch.no_grad():
    eval_mse = ((model(xe, ye) - ye) ** 2).mean(0)
z, r = zero_mse(xe, ye), ridge_mse(xe, ye)
print(f"eval-set MSE of memorised model: {eval_mse.mean():.3f} (predict-0 {z.mean():.3f}, ridge {r.mean():.3f})")

fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
a.plot(losses, label="train loss (the 8 memorised sequences)")
a.axhline(z.mean(), color="C0", ls="--", label="predict 0 (eval avg)")
a.axhline(r.mean(), color="C1", ls="--", label="ridge (eval avg)")
a.set(xlabel="step", ylabel="MSE", yscale="log", title="Memorising one batch")
a.legend(loc="lower left")
pos = range(1, len(z) + 1)
b.plot(pos, z, "o-", label="predict 0")
b.plot(pos, r, "o-", label="ridge (optimal)")
b.plot(pos, eval_mse, "o-", label="memorised model")
b.set(xlabel="position i", ylabel="MSE", yscale="log", title="Same model on 10k NEW sequences")
b.legend()
fig.tight_layout()
fig.savefig("figures/overfit.png", dpi=150)
