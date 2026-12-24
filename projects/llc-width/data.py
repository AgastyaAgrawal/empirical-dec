import torch
import matplotlib.pyplot as plt

D, N, SIGMA = 4, 16, 0.1


def sample(batch, n=N, d=D, sigma=SIGMA, device="cpu"):
    w = torch.randn(batch, d, device=device) / d**0.5
    x = torch.randn(batch, n, d, device=device)
    y = (x @ w.unsqueeze(-1)).squeeze(-1) + sigma * torch.randn(batch, n, device=device)
    return x, y, w


def tokenize(x, y):
    b, n, d = x.shape
    x_tok = torch.cat([x, torch.zeros_like(x[..., :1])], -1)
    y_tok = torch.cat([torch.zeros_like(x), y.unsqueeze(-1)], -1)
    return torch.stack([x_tok, y_tok], 2).reshape(b, 2 * n, d + 1)


if __name__ == "__main__":
    torch.manual_seed(0)
    x, y, w = sample(100_000)
    print(f"Var(y): empirical {y.var():.4f}, theory {1 + SIGMA**2:.4f}")

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    a.hist(y.flatten(), bins=100, density=True, alpha=0.7, label="y")
    g = torch.linspace(-4, 4, 200)
    s2 = 1 + SIGMA**2
    a.plot(
        g,
        torch.exp(-(g**2) / (2 * s2)) / (2 * torch.pi * s2) ** 0.5,
        label=r"$\mathcal{N}(0, 1+\sigma^2)$",
    )
    a.set(xlabel="y", title="Marginal of y (all sequences)")
    a.legend()

    for i in range(4):
        b.scatter(x[i] @ w[i], y[i], s=15, label=f"sequence {i}")
    b.plot([-2, 2], [-2, 2], "k--", lw=1)
    b.set(
        xlabel=r"$w^\top x$",
        ylabel="y",
        title=f"Each sequence: y ≈ its own rule (n={N})",
    )
    b.legend()
    fig.tight_layout()
    fig.savefig("figures/data.png", dpi=150)
