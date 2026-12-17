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
