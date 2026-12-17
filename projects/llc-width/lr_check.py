from train import train

WIDTHS, LRS, STEPS = [16, 32, 64, 128], [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], 30_000

if __name__ == "__main__":
    for width in WIDTHS:
        for lr in LRS:
            train(lr=lr, width=width, steps=STEPS)
