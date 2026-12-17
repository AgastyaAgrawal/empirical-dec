# Plan: LLC vs width

Question: how does the local learning coefficient of the drill02 in-context linear regression transformer change as width doubles (16 → 32 → 64 → 128)?

## Confounders

1. Training budget: at a fixed number of steps, wider models are less converged. Train each width to convergence and check whether the functions differ (q, per-position error).
2. LR tuned at width 64: the best LR likely falls with width.
3. w* is not at a minimum: constant LR + Adam noise leave the final weights bouncing around the basin. Decay the LR to zero at the end.
4. Sampler bias grows with P (parameter count): the bias from ε sums over every parameter direction, so the same ε inflates λ̂ more at larger width. Extrapolate ε → 0 separately for each width.

   **Why bias matters even though we only want a pattern.** The pattern we see is in λ̂, not λ. If λ̂ = λ + bias(width), any trend across widths could come from the estimator. The blog showed the bias is upward and grows with ε (true λ = 5: 4.89 at ε = 3e-6, 8.7 at 1e-4, 18.4 at 3e-4), and since every parameter direction adds some, it also grows with P. At a fixed ε, λ̂ could rise with width while the true λ stays flat: a false "LLC increases with width". Removing the bias separately at each width (ε → 0 extrapolation) is what lets us call the pattern a property of the model. So we do need the absolute value after all: not as a precise number, but with a bias that doesn't vary with width.
5. Stage differences between seeds (w128 s1 missed a late drop in drill02). Use ≥3 seeds and check every loss curve.
6. What is plotted: raw λ̂, or λ̂/(d/2). Decide before seeing the data.

## Steps

0. Set up `projects/llc-width/`: `log.md`, `figures/`, `checkpoints/` (gitignored), and copies of model/data/baselines from drill02.
1. Write the question, a hypothesis, and the confounders in `log.md`.
2. Training protocol (v1: keep it simple, add complexity later). Start it on Colab.
   - LR check (`lr_check.py`): 3e-4 / 1e-3 / 3e-3 at w16 and w128, 30k steps each.
   - Main runs: all 4 widths, 300k steps, the chosen LR, constant (no decay), 1 seed (more later). Save final weights to Drive.
   - Convergence checked afterwards: the windowed mean of eval q changes by less than its own noise over the last windows. Watch for plateaus (a flat stretch before a drop is not convergence). Later, with more evals, a Cauchy-style criterion.
3. SGLD sampler in torch, with chains run in parallel by vmap (GPU-friendly).
4. Validate on a known answer: reproduce the blog's linear regression (λ = 5, ≈4.89 at small ε).
5. Debug on drill02 `main_step100000.pt`: chain traces, an ε sweep, a γ check, and settle n and MSE vs Gaussian NLL (σ = 0.1).
6. When training finishes: check the functions per width (q, per-position error).
7. Per width × seed calibration: ε sweep, extrapolate to ε → 0 with an interval, check γ stability.
8. Main plot: λ̂ vs params, with intervals and a d/2 reference line.
9. Attacks, then the claim, then the write-up.
