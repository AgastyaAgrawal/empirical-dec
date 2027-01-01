import torch
from torch.func import functional_call, grad_and_value, vmap


def estimate_llc(model, X, Y, nbeta, eps, gamma=100.0, steps=2000, burn=500, chains=8, batch=256, seed=0, log_every=0):
    w0 = {k: v.detach() for k, v in model.named_parameters()}
    loss = lambda w, x, y: ((functional_call(model, w, (x, y)) - y) ** 2).mean()
    grad_loss = vmap(grad_and_value(loss))
    with torch.no_grad():
        L0 = loss(w0, X, Y).item()
    gen = torch.Generator(X.device).manual_seed(seed)
    w = {k: v.expand(chains, *v.shape).clone() for k, v in w0.items()}
    trace = []
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(X), (chains, batch), device=X.device, generator=gen)
        g, l = grad_loss(w, X[idx], Y[idx])
        for k in w:
            noise = torch.randn(w[k].shape, device=X.device, generator=gen)
            w[k] += -eps / 2 * (nbeta * g[k] + gamma * (w[k] - w0[k])) + eps**0.5 * noise
        trace.append(l)
        if log_every and step % log_every == 0:
            t = torch.stack(trace)
            running = nbeta * (t[burn:].mean() - L0) if step > burn else float("nan")
            print(f"  step {step}/{steps}  mean loss (last {log_every}) {t[-log_every:].mean():.4f}  L0 {L0:.4f}  running lambda_hat {running:.1f}", flush=True)
    trace = torch.stack(trace)
    return nbeta * (trace[burn:].mean(0) - L0), trace, L0
