## Data

We will continue to have sequence examples and train our network on that. Suppose there are $n$ input output pairs per example, we fix the dimensionality to be $d$. For a given example:  Our statistical model is so that each pair is given by $y = w^Tx + e$. We are going to be focusing on the realizable case, so we need the true parameter $w$. Sample it from the gaussian distribution. Now sample $x$ from a gaussian distribuiton and get the corresponding $y$. We sample $e$ as well from the gaussian distribution. All standard. 

Each example has this independenly. 


## Visualizing and checking the data 
Per sequence (independently): $w \sim \mathcal N(0, I_d/d)$; then for each of the $n$ pairs, $x \sim \mathcal N(0, I_d)$, $e \sim \mathcal N(0, \sigma^2)$, $y = w^\top x + e$. All of $w, x, e$ independent.

**Var(y) on paper.** $E[y] = 0$. $E[y^2] = E[(w^\top x)^2] + \sigma^2 = \sum_{i,j} E[w_i w_j] E[x_i x_j] + \sigma^2 = \sum_{i,j} \tfrac{\delta_{ij}}{d}\delta_{ij} + \sigma^2 = 1 + \sigma^2$.

Why scale $w$ by $1/d$: signal variance is 1 regardless of $d$.

Choice: $\sigma = 0.1$ ($\sigma^2 = 0.01$) → Var(y) = 1.01. This is also the expected MSE of always predicting 0 (step 4 / step 6 baseline). Placeholder — check against Wang et al.

Fixed $d = 4$, $n = 16$ pairs per sequence (`data.py`).

**Check passed:** over all 1.6M pairs (100k sequences × 16), mean = −0.0007 (theory 0), var = 1.0117 (theory 1.0100).

**figures/data.png:** $y$ isn't Gaussian (the dot product $w^\top x$ has a Bessel-type density, plus noise) — expected. The interesting part: the scale of $y$ varies a lot between sequences, since each has its own $w$. That's what makes training interesting — the model must infer each rule from context.

We have now analysed the data, and it seems good.

## An update 

I am going to be doing more this drill. What was interesting to me is why attention mechanism should be even considered here in the first place, and it turns out the symmetry invariance that we want to capture actually lead to deepset models, which we should expect to work very well. We can simply use ridge regression for this though, and transformers work as well and they do in context learning very well. So we are going to compare the four, and try to understand graph neural networks (this explains the symmetry of transformers). This will be a productive task where we learn the important principle "symmetry guides architecture" and see how transformers follow this principle. We "thus" also see why they are good at in context learning. 

## Step 3 — tokens

`tokenize(x, y)` in `data.py`: each token has $d+1$ slots; x-token $= [x, 0]$, y-token $= [0,\dots,0, y]$; interleaved $x_1, y_1, x_2, y_2, \dots$ → shape `(batch, 2n, d+1)` = `(B, 32, 5)`. Position is *not* a slot — it's added as a learned positional embedding inside the model (step 5). Prediction of $y_i$ is read at the $x_i$ token.

**Check passed:** printed one sequence ($n=3$): rows alternate x-token, y-token in the right order, values match `x` and `y`.

## Step 4 — baselines

Before we train an architecture to the parsed data to do our prediction task, we must first decide on baselines (we shoul do it beforehand to not be involved with biases). The first baseline checks whether the model is still unlearned, so it just predicts 0 every time. The second baseline does ridge regression. It turns out that the optimal predictor (bayesian makes sense) is actually the solution to ridge regression. So we check against these two baselines. The figures are there and the numbers are as below. 


`baselines.py`, fixed eval set: 10k sequences, seed 1234 (reuse for every later eval). Figure: `figures/baselines.png`.

- **Predict 0** ("learned nothing"): ≈ 1.01 at every position (range 1.00–1.05 = sampling noise; y² is heavy-tailed, SE ≈ 0.02 with 10k seqs).
- **Ridge, λ = dσ² = 0.04** (Bayes-optimal = posterior mean of w): 1.05 at pos 1 (no examples, ŵ = 0, same as predict 0) → 0.31 at pos 4 → 0.13 at pos 5 (first with ≥ d examples) → 0.014 at pos 16. Doesn't reach σ² = 0.01: with 15 examples ŵ is still uncertain, ≈ σ²(1 + d/(n−d−1)) ≈ 0.014.
- **Check:** λ = dσ² beats λ/10 and 10λ (mean MSE 0.191 vs 0.201, 0.212) — consistent with it being optimal.

## Step 5 — model

We are going to be using a transformer to predict the $w$ (so actually, these are our statistical models in this experiment). We built that. 

`model.py`: `Transformer(d=4, n=16, width=64, n_heads=4, n_layers=2)`, 102,593 params. Linear embed (5 → 64) + learned positional embedding (32 × 64) → 2 pre-LayerNorm blocks (causal multi-head attention + GELU MLP 4×width, residuals) → final LayerNorm → Linear(64 → 1). Prediction of $y_i$ = output at the $x_i$ token (`out[:, ::2]`), shape `(B, 16)`.

**Leak test passed** (untrained model, add 10 to one input):
- perturb $y_7$ → preds 0..7 unchanged, preds 8+ changed (model can't see the answer it predicts, but does use it later).
- perturb $x_7$ → preds 0..6 unchanged, pred 7 changed.
- Sanity of the test itself: reading at y-tokens instead (`out[:, 1::2]`) fails it — pred 7 moves when $y_7$ changes.



## Step 6 — untrained model vs predict-0

We now compare the model against the predict-0 baseline before the training process starts, so we actually see the improvement it makes. It is suprisingly close to predict-0, and the reason found out is that the initialized weights are small. 
`untrained.py`, figure `figures/untrained.png`. Untrained preds: mean −0.06, std 0.33, uncorrelated with y (scatter is a blob).
Overall MSE: untrained **1.140** vs predict-0 **1.019** — not equal, but exactly explained: preds are independent of y, so MSE = E[y²] + E[pred²] = 1.019 + (0.333² + 0.062²) = 1.134 ✓. Flat across positions, as expected (no context use).

## Step 7 — memorise one batch

`overfit.py`: one fixed batch of 8 sequences (128 targets), Adam lr 1e-3, 2000 steps (~9 s CPU).
**Passed:** loss 1.10 → 0.0026 (step 100) → 4e-8 (step 300) → ~1e-14 (float32 precision). Loop, loss, gradients and wiring work.
Two blips (steps ~320 and ~1180, loss jumps up to ~1e-2–1e0, recovers in ~200–300 steps): Adam near zero loss — gradients ~0 make its second-moment estimate tiny, so one small gradient produces a large step. Harmless here.
On the 10k eval set the memorised model scores 1.42 — *worse* than predict-0 (1.02), flat across positions; ridge averages 0.19. Memorising ≠ learning (`figures/overfit.png`). Train loss below the ridge floor isn't a contradiction: ridge is optimal on *new* sequences; here the model has memorised these 128 targets, noise included.

## Step 8 — real training run

`train.py`: `train(lr, width, seed, steps, ...)` — fresh batch of 64 each step, Adam lr 1e-3, width 64, 20k steps (~10 min CPU, ~33 steps/s). Eval on fixed 10k set every 200 steps; checkpoints every 2k steps + metrics in `checkpoints/main_*` (gitignored, 4.6 MB). Figure `figures/main.png` (log x-axis — linear axis hid the stage).

- **Stage 1 (steps 0–~250): plateau at predict-0.** Eval 1.14 → 1.02 by step 200, and the step-200 per-position curve sits exactly on predict-0: model learned "output ≈ 0", ignores context.
- **Sudden drop (~250–400):** eval 1.02 → 0.54. Starts using context — at step 400 positions 2–5 improve, later positions flat at ~0.45.
- **Slow phase (400–20k):** 0.36 (1k) → 0.30 (3k) → 0.25 (10k) → **0.241** (20k). Still decreasing at 20k → undertrained.
- **vs optimal at 20k:** near ridge at positions 1–3; gap grows with position — pos 16: 0.039 vs ridge 0.014 (≈2.7×). Model's hardest job is using *many* examples well.
- Never below ridge ✓ (no leak). Train ≈ eval (fresh data → no overfitting) ✓.
- Odd: small uptick at position 16 at intermediate steps. Not explained.

**Rerun on Colab T4 (commit b858f29):** 2 min 35 s vs ~13 min on M3 CPU (~5×). Different RNG stream (GPU) → effectively a second seed; same picture (plateau to ~200, drop 200–400, ~0.24 at 20k, still falling). `figures/main.png` is now the Colab run. Checkpoints backed up to Drive (`MyDrive/empirical-dec/drill02/checkpoints`).

I have used the cosine decay for Adam Learning Rate for stabilization. 
