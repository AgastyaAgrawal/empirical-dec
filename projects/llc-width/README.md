# LLC vs width

**Question.** How does the local learning coefficient (LLC) of a small transformer change as its width doubles, 16 → 32 → 64 → 128?

The LLC, from singular learning theory, measures the effective complexity of a model near its trained weights. The transformer is trained on in-context linear regression, where the optimal predictor (ridge regression) is known.

**Hypothesis.** The estimated LLC grows with width, but more slowly than half the parameter count. Once extra width stops reducing the loss, the LLC stops changing too. It is falsified if the LLC keeps growing after the loss has flattened.

**Status: in progress.** Training runs and the estimator check are done. Calibration of the estimator across widths is under way, so there is no LLC-vs-width result yet.

## Setup

- **Task:** each sequence has its own rule $w$ and 16 pairs with $y = w^\top x + e$, where $x \in \mathbb{R}^4$ and the noise has standard deviation 0.1. The model has to infer $w$ from context.
- **Model:** 2-layer pre-LayerNorm transformer with 4 heads, from 7,217 parameters (width 16) to 401,793 (width 128).
- **Training:** Adam, constant learning rate 1e-3, a fresh batch every step, 300k steps, one seed so far.

## Results so far

**1. One learning rate works at every width.** Of five tested on 30k-step runs, only 1e-3 trains all four widths to within 0.01 of their best loss. The largest usable rate falls as width grows.

**2. Wider models get closer to optimal, with diminishing returns.** Widths 64 and 128 are nearly the same at 300k steps. The remaining gap to ridge is largest around positions 7 to 9.

![Error at each position, compared with ridge regression](figures/positions.png)

**3. The LLC estimator passes a known-answer test.** On linear regression with true LLC 5, it gives 4.77 ± 0.28 at the smallest step size. The estimate rises with step size, reaching 8.32 at 1e-4.

## Why calibration comes first

The step-size bias also grows with the number of parameters. At a fixed step size, the estimate could rise with width even if the true LLC did not. So the plan is to extrapolate to zero step size separately at each width, and to check sensitivity to the localization strength $\gamma$, before comparing widths.

## Files

| File | What it does |
|---|---|
| [`log.md`](log.md) | Full log: decisions, numbers, assumptions |
| [`plan.md`](plan.md) | Confounders and planned steps |
| [`model.py`](model.py), [`data.py`](data.py), [`baselines.py`](baselines.py) | Transformer, task, ridge baseline |
| [`train.py`](train.py), [`extend.py`](extend.py) | Resumable training; extension to 300k steps |
| [`llc.py`](llc.py), [`check_llc_linreg.py`](check_llc_linreg.py) | LLC estimator and its known-answer test |
| [`calibrate.py`](calibrate.py) | Step-size and $\gamma$ sweeps at each width |
