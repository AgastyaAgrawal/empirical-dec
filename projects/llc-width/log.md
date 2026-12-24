# Log

Question: How does the LLC scale as we scale the width (embedding space dimension) of the transformer trained to do in context learning (exact setup given below). 

When one looks at the training dynamics of the transformer for this task, one will be able to see (as observed in Hoogland et al. 2024, *Loss Landscape Degeneracy and Stagewise Development in Transformers*) that the stages of the training (to be defined properly) correspond to sharp changes of the LLC estimator, which gives us an idea about when the model is acquiring structure (minimizing loss) and when it is simplifying (minimizing entropy). We know that the absolute value of the LLC is not a good value to estimate much. 

But how does the LLC change as we increase the capacity of the model? Can anything be said here? We wish to do a controlled experiment and observe that.

For our particular experiment, the hypothesis is that as the model width (capacity) increases, it becomes closer to the optimal attained by ridge regression, and the LLC changes accordingly (increases, but not as much as the capacity itself). There should be some kind of capacity threshold, after which increasing the capacity does not change the loss a lot, and then we should observe that the LLC does not change as well.

Falsifiable version: λ̂ increases with width but more slowly than $P/2$ ($P$ = parameter count), and once the gap to ridge $q = \log(L/L_{\text{ridge}})$ stops shrinking (the threshold width: where $q$ stops falling by more than seed noise), λ̂ stops changing as well. Falsified if λ̂ keeps growing after $q$ has flattened.

Upshot: Without worrying about the training time as the confounder, we can track LLC and if it does not change a lot, we can say that we have reached the capacity thresholds. There may be other upshots as well.

## Setup

**Data** (same as drill02). Per sequence, independently: $w \sim \mathcal N(0, I_d/d)$; for each of the $n$ pairs, $x \sim \mathcal N(0, I_d)$, $e \sim \mathcal N(0, \sigma^2)$, $y = w^\top x + e$. $d = 4$, $n = 16$, $\sigma = 0.1$, so Var(y) = 1.01. Each sequence has its own $w$, so the model has to infer the rule from context.

**Tokens.** Each token has $d+1$ slots: x-token $= [x, 0]$, y-token $= [0,\dots,0, y]$, interleaved $x_1, y_1, \dots, x_n, y_n$, giving shape `(batch, 32, 5)`. The prediction of $y_i$ is read at the $x_i$ token.

**Model** (`model.py`). Linear embed ($5 \to W$) + learned positional embedding ($32 \times W$) → 2 pre-LayerNorm blocks (causal 4-head attention + GELU MLP with hidden size $4W$, residuals) → final LayerNorm → Linear($W \to 1$).

| width $W$ | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| params $P$ | 7,217 | 26,721 | 102,593 | 401,793 |

**Baselines** (`baselines.py`, fixed eval set: 10k sequences, seed 1234). Predict 0: MSE ≈ 1.01. Ridge with $\lambda = d\sigma^2 = 0.04$ (Bayes-optimal, the posterior mean of $w$): average MSE 0.191 over positions, falling to 0.014 at position 16.

**Training.** Online: a fresh batch of 64 sequences every step (data never repeats), MSE loss, Adam, constant LR (no decay for v1), seed 0. LR picked by a short check of 3e-4 / 1e-3 / 3e-3 at $W$ = 16 and 128. Main budget 300k steps per width, eval every 200 steps on the fixed eval set; convergence checked afterwards from the windowed eval $q$.

**LLC.** Measured at the final weights, on the fixed eval set (possibly a larger one), with an SGLD estimator (see `plan.md`).

## Training code 

Train.py: Steps = 300,000. Batch = 64. evaluation every 200 steps.  



## Pipeline

Principle: never run the same thing twice. Every run is saved so it can be reused or extended later, and the setup is built for the large-scale version from the start, not just v1.

1. **Train code, run many times.** Each run is named `w{W}_lr{lr}_s{seed}` and saves:
   - weights at log-spaced steps + every 10k (for stages and LLC over training);
   - the full state (weights + Adam + step) at the latest point, so the run can be extended;
   - its config (all hyperparameters + git commit).
   
   Checkpoints are written straight to Drive (Colab's disk is wiped on disconnect); metrics go to W&B, with run id = run name, so an extension continues the same W&B run.
2. **LR check across all 4 widths** (3e-4 / 1e-3 / 3e-3, 30k steps). The criterion for "works" is fixed before looking. The LR schedule (constant, and its value) then stays fixed until very late. **Note for later:** vary the schedule at the end. Cosine decay can't be extended (it depends on the total steps); warmup-stable-decay (WSD) can (branch the decay off a saved checkpoint). Constant is preferred only if it actually works: results must not get worse for the sake of convenience.
3. **Extend the winning runs** to a longer budget. With a constant LR and online data, extending is equivalent to a fresh longer run.
4. **Stages + LLC analysis** on these runs: stages, LLC estimates, bias correction (ε → 0), intervals. Needs the sampler validated first (plan steps 3–4) and the eval-set size n decided. LLC results are cached, keyed by (run, step, ε, γ, nβ, n, chains), so nothing is recomputed.
5. **Large-scale extension:** extend the runs further and add seeds (new runs, not extensions).

## LR check (30k steps, seed 0)

`lr_check.py`, figures `figures/lr_check.png` (curves) and `figures/lr_check_u.png` (loss vs LR). Quantity: eval MSE, mean of the last 10 evals (28k–30k). Sanity check: the lr 1e-3 runs match drill02's seed-0 width sweep to 3 decimals at every step checked, so the new pipeline did not change training.

**Seed noise** (drill02 seeds 0 and 1, lr 1e-3, mean eval MSE over 28k–30k; one difference per width, so a crude estimate):

| | w16 | w32 | w64 | w128 |
|---|---|---|---|---|
| \|seed 0 − seed 1\| | 0.001 | 0.004 | 0.003 | 0.010 |

| width gap | w16→32 | w32→64 | w64→128 |
|---|---|---|---|
| seed 0 | 0.032 | 0.007 | 0.006 |
| seed 1 | 0.037 | 0.006 | −0.007 |

From w32 upward the seed noise is as large as the gap between widths (w64→w128 even changes sign), so at 30k steps with one seed, widths 32–128 can't be told apart by loss. Longer training and more seeds are both needed.

**Criterion for an LR that "works"** (fixed before reading the extended grid): (1) it trains (leaves the predict-0 plateau, doesn't diverge), and (2) its last-10 mean is within 0.01 of the best LR at that width. 0.01 = the largest seed difference above; a finer tolerance can't be told apart from noise.

**Results** (✗ = did not train, stuck at predict-0 ≈ 1.0):

| width | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 |
|---|---|---|---|---|---|
| 16 | 0.410 | 0.308 | 0.277 | **0.269** | 0.271 |
| 32 | 0.292 | 0.259 | 0.245 | **0.237** | 0.291 |
| 64 | 0.241 | **0.238** | **0.238** | 0.249 | ✗ 1.018 |
| 128 | 0.240 | **0.226** | 0.232 | ✗ 0.935 | ✗ 1.018 |

Every width's best LR is bracketed (higher on both sides; at w16 the right side is nearly flat, within noise). LRs that work: w16 {1e-3, 3e-3, 1e-2}, w32 {1e-3, 3e-3}, w64 {1e-4, 3e-4, 1e-3} (3e-3 misses by 0.001), w128 {3e-4, 1e-3}.

- The working range slides to smaller LRs as width grows; **1e-3 is the only LR that works at every width.**
- The largest LR that trains at all falls with width (1e-2 fails from w64, 3e-3 fails at w128); w32 at 1e-2 and w64 at 3e-3 sat on a plateau for 7–12k steps before dropping.
- Ranking is for a 30k budget; small LRs are still falling, so the range may shift toward smaller LRs with longer training. Re-check after extending.

## Decisions

- LR: constant 1e-3 at every width (re-check after extending).
- Metric: eval MSE (no q).
- LLC loss: MSE, with nβ calibrated as a hyperparameter. The true λ is unchanged by rescaling the loss, but the estimate is not (50 × MSE acts like 50 × nβ). The σ = 0.1 Gaussian NLL assumes prediction noise σ² = 0.01, while the prediction task itself is much noisier (even Bayes-optimal ridge has MSE 1.05 → 0.014 across positions, 0.19 on average), so it would build in the wrong scale.

## LLC estimator check (plan step 4)

`llc.py` (`estimate_llc`): the blog's SGLD estimator, with all chains run in parallel (vmap) and each chain drawing its own minibatches; MSE loss. Checked with `check_llc_linreg.py` on the blog's linear regression (n = 10k, d = 10, σ = 0.5, true λ = d/2 = 5; γ = 100, batch 256, 4000 steps, burn 1000, 8 chains; nβ = n/log n, divided by 2σ² because the blog's loss was the Gaussian NLL = MSE/(2σ²)):

| ε | 3e-6 | 1e-5 | 3e-5 | 1e-4 |
|---|---|---|---|---|
| λ̂ (± SEM) | 4.77 ± 0.28 | 5.24 ± 0.27 | 5.97 ± 0.28 | 8.32 ± 0.28 |
| blog | 4.89 | 4.83 | 5.46 | 8.71 |

Every value agrees with the blog within about 1.5 combined SEM, with the same upward bias as ε grows. Passed: the estimator is fine.
