import sys
from train import train

RUNS, STEPS = [(64, 3e-4), (64, 1e-3), (128, 3e-4), (128, 1e-3), (16, 1e-3), (32, 1e-3)], 300_000

if __name__ == "__main__":
    width, lr = int(sys.argv[1]), float(sys.argv[2])
    train(lr=lr, width=width, steps=STEPS)
