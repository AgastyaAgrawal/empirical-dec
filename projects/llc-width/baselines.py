import torch
import matplotlib.pyplot as plt
from data import sample, D, N, SIGMA

LAM = D * SIGMA**2


def eval_set(batch=10_000, seed=1234):
    torch.manual_seed(seed)
    return sample(batch)


def zero_mse(x, y):
    return (y**2).mean(0)


def ridge_sq_err(x, y, lam=LAM):
    errs = []
    for i in range(y.shape[1]):
        X, Y = x[:, :i], y[:, :i]
        A = X.transpose(1, 2) @ X + lam * torch.eye(x.shape[-1])
        w_hat = torch.linalg.solve(A, (X.transpose(1, 2) @ Y.unsqueeze(-1))).squeeze(-1)
        errs.append(((x[:, i] * w_hat).sum(-1) - y[:, i]).pow(2))
    return torch.stack(errs, dim=1)


def ridge_mse(x, y, lam=LAM):
    return ridge_sq_err(x, y, lam).mean(0)


if __name__ == "__main__":
    x, y, _ = eval_set()
    z, r = zero_mse(x, y), ridge_mse(x, y)
    print("pos   zero    ridge")
    for i in range(N):
        print(f"{i+1:3d}  {z[i]:.4f}  {r[i]:.4f}")
    for lam in [LAM / 10, LAM, LAM * 10]:
        print(f"lambda={lam:.3f}: mean ridge MSE {ridge_mse(x, y, lam).mean():.5f}")

    pos = range(1, N + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, scale in zip(axes, ["linear", "log"]):
        ax.plot(pos, z, "o-", label="predict 0 (learned nothing)")
        ax.plot(pos, r, "o-", label=rf"ridge, $\lambda=d\sigma^2$ (optimal)")
        ax.axhline(SIGMA**2, color="k", ls="--", lw=1, label=r"noise floor $\sigma^2$")
        ax.axvline(D + 1, color="gray", ls=":", lw=1)
        ax.set(xlabel="position i (predicting $y_i$ from $i-1$ examples)", ylabel="MSE", yscale=scale, title=f"{scale} scale")
    axes[0].legend()
    fig.suptitle(f"Baselines (d={D}, σ={SIGMA}, 10k eval sequences)")
    fig.tight_layout()
    fig.savefig("figures/baselines.png", dpi=150)
