import torch
import torch.nn as nn
from data import tokenize, D, N


def causal_mask(T, device=None):
    return torch.ones(T, T, dtype=torch.bool, device=device).tril()


def attention(q, k, v):
    scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
    scores = scores.masked_fill(~causal_mask(q.shape[-2], q.device), float("-inf"))
    return scores.softmax(-1) @ v


class SelfAttention(nn.Module):
    def __init__(self, width, n_heads):
        super().__init__()
        assert width % n_heads == 0
        self.n_heads = n_heads
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, h):
        B, T, W = h.shape
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q, k, v = (t.view(B, T, self.n_heads, W // self.n_heads).transpose(1, 2) for t in (q, k, v))
        o = attention(q, k, v).transpose(1, 2).reshape(B, T, W)
        return self.out(o)


class Block(nn.Module):
    def __init__(self, width, n_heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = SelfAttention(width, n_heads)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, h):
        h = h + self.attn(self.ln1(h))
        return h + self.mlp(self.ln2(h))


class Transformer(nn.Module):
    def __init__(self, d=D, n=N, width=64, n_heads=4, n_layers=2):
        super().__init__()
        self.embed = nn.Linear(d + 1, width)
        self.pos = nn.Parameter(torch.randn(2 * n, width) * 0.02)
        self.blocks = nn.Sequential(*[Block(width, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)

    def forward(self, x, y):
        h = self.embed(tokenize(x, y)) + self.pos
        out = self.head(self.ln_f(self.blocks(h))).squeeze(-1)
        return out[:, ::2]  # prediction of y_i is read at the x_i token


if __name__ == "__main__":
    from data import sample
    torch.manual_seed(0)
    model = Transformer()
    print(f"params: {sum(p.numel() for p in model.parameters()):,}")

    x, y, _ = sample(8)
    pred = model(x, y)
    print("output shape:", tuple(pred.shape), "(batch, n)")

    i = 7
    y2 = y.clone(); y2[:, i] += 10
    p2 = model(x, y2)
    print(f"perturb y_{i}: preds 0..{i} unchanged:", torch.allclose(pred[:, :i + 1], p2[:, :i + 1]),
          f"| preds {i+1}.. changed:", not torch.allclose(pred[:, i + 1:], p2[:, i + 1:]))

    x2 = x.clone(); x2[:, i] += 10
    p3 = model(x2, y)
    print(f"perturb x_{i}: preds 0..{i-1} unchanged:", torch.allclose(pred[:, :i], p3[:, :i]),
          f"| pred {i} changed:", not torch.allclose(pred[:, i], p3[:, i]))
