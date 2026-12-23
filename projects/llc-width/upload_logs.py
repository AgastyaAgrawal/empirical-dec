import sys
import wandb
from train import CKPT_DIR

api = wandb.Api()
for name in sys.argv[1:]:
    api.run(f"{api.default_entity}/llc-width/{name}").upload_file(f"{CKPT_DIR}/{name}/log.pt", root=f"{CKPT_DIR}/{name}")
    print("uploaded", name)
