import json
import os
import subprocess
import torch
import wandb
from model import Transformer
from data import sample
from baselines import eval_set, ridge_mse

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_DIR = os.environ.get("CKPT_DIR", "checkpoints")
LOG_STEPS = {round(10 ** (i / 10)) for i in range(61)} | {0}  # ~10 per decade, up to 1e6


def run_name(width, lr, seed):
    return f"w{width}_lr{lr:g}_s{seed}"


def load_log(name, api=None):
    api = api or wandb.Api()
    api.run(f"{api.default_entity}/llc-width/{name}").file("log.pt").download(root=f"checkpoints/{name}", replace=True)
    return torch.load(f"checkpoints/{name}/log.pt")


def train(lr, width, seed=0, steps=30_000, batch=64, eval_every=200):
    assert steps % eval_every == 0, "state is saved at evals, so steps must be a multiple of eval_every"
    name = run_name(width, lr, seed)
    run_dir = f"{CKPT_DIR}/{name}"
    os.makedirs(run_dir, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    config = dict(lr=lr, width=width, seed=seed, batch=batch, schedule="constant", optimizer="adam")
    json.dump(config | dict(steps=steps, commit=commit), open(f"{run_dir}/config.json", "w"), indent=1)

    xe, ye, _ = eval_set()
    ridge_pos = ridge_mse(xe, ye).to(DEVICE)
    xe, ye = xe.to(DEVICE), ye.to(DEVICE)
    torch.manual_seed(seed)
    model = Transformer(width=width).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    set_rng, get_rng = (torch.cuda.set_rng_state, torch.cuda.get_rng_state) if DEVICE == "cuda" else (torch.set_rng_state, torch.get_rng_state)

    start, log = 0, {"step": [], "eval": [], "q": [], "train": [], "eval_pos": []}
    if os.path.exists(f"{run_dir}/state.pt"):
        state = torch.load(f"{run_dir}/state.pt", map_location="cpu")
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"]); set_rng(state["rng"])
        start, log = state["step"] + 1, torch.load(f"{run_dir}/log.pt")
        if start > steps:
            return model, log
    wandb.init(project="llc-width", id=name, name=name, resume="allow", config=config)
    wandb.save(f"{run_dir}/log.pt", base_path=run_dir, policy="live")  # so the laptop can fetch it via load_log

    loss = torch.tensor(float("nan"))
    for step in range(start, steps + 1):
        if step > 0:
            x, y, _ = sample(batch, device=DEVICE)
            loss = ((model(x, y) - y) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if step % eval_every == 0:
            with torch.no_grad():
                pos = ((model(xe, ye) - ye) ** 2).mean(0)
            q = (pos / ridge_pos).log().mean().item()
            for k, v in dict(step=step, eval=pos.mean().item(), q=q, train=loss.item(), eval_pos=pos.cpu()).items():
                log[k].append(v)
            wandb.log(dict(eval=log["eval"][-1], q=q, train=log["train"][-1]), step=step)
            print(f"[{DEVICE}] {name} step {step:6d}  eval {pos.mean():.4f}  q {q:.3f}", flush=True)
            torch.save(log, f"{run_dir}/log.pt")
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), rng=get_rng(), step=step), f"{run_dir}/state.pt")
        if step in LOG_STEPS or step % 10_000 == 0:
            torch.save(model.state_dict(), f"{run_dir}/step{step}.pt")
    wandb.finish()
    return model, log
