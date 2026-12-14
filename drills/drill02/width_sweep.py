import os
import sys
from train import train

seed = int(sys.argv[1])
for width in [16, 32, 64, 128]:
    name = f"w{width}_s{seed}"
    if not os.path.exists(f"checkpoints/{name}_log.pt"):
        train(lr=1e-3, schedule="constant", width=width, seed=seed, ckpt_every=10_000, name=name)
