import torch


def causal_mask(T, device=None):
    return torch.ones(T, T, dtype=torch.bool, device=device).tril()


def attention(q, k, v):
    scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
    scores = scores.masked_fill(~causal_mask(q.shape[-2], q.device), float("-inf"))
    return scores.softmax(-1) @ v


if __name__ == "__main__":
    torch.manual_seed(0)
    print(causal_mask(5).int())
    q, k, v = torch.randn(3, 1, 8, 4).unbind(0)
    out = attention(q, k, v)
    k2, v2 = k.clone(), v.clone()
    k2[:, 5:], v2[:, 5:] = torch.randn(1, 3, 4), torch.randn(1, 3, 4)
    out2 = attention(q, k2, v2)
    print("positions 0-4 unchanged after perturbing 5+:", torch.allclose(out[:, :5], out2[:, :5]))
    print("position 5+ changed:", not torch.allclose(out[:, 5:], out2[:, 5:]))
