import math
import torch
import torch.nn as nn
from llc import estimate_llc

torch.manual_seed(0)
n, d, sigma = 10_000, 10, 0.5
X = torch.randn(n, d)
w_true = torch.randn(d)
Y = X @ w_true + sigma * torch.randn(n)
w_star = torch.linalg.lstsq(X, Y.unsqueeze(1)).solution.squeeze(1)


class Linear(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.w = nn.Parameter(w.clone())

    def forward(self, x, y):
        return x @ self.w


nbeta = n / math.log(n) / (2 * sigma**2)
blog = {3e-6: 4.89, 1e-5: 4.83, 3e-5: 5.46, 1e-4: 8.71}
print("true LLC = d/2 =", d / 2)
for eps, ref in blog.items():
    lam, _, _ = estimate_llc(Linear(w_star), X, Y, nbeta=nbeta, eps=eps, steps=4000, burn=1000, chains=8, batch=256)
    print(f"eps {eps:.0e}: lambda_hat {lam.mean():.2f} ± {lam.std() / 8**0.5:.2f} (blog {ref})")
