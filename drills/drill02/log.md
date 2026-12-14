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

`train.py`: `train(lr, width, seed, steps, ...)` — fresh batch of 64 sequences each step (no epochs: data never repeats), Adam, width 64. Eval on the fixed 10k set every 200 steps; checkpoints every 2k steps + metrics in `checkpoints/main_*` (gitignored; backed up to Drive `MyDrive/empirical-dec/drill02/checkpoints`, zip downloaded locally). Runs on Colab T4: I write + push here, pull + run on Colab, push figures back.

**History.** First run: 20k steps, constant lr 1e-3 (CPU ~13 min; Colab T4 rerun 2.5 min, same picture). Ended at eval 0.241, still falling → undertrained.
**Final run (commit daf0643):** 100k steps, lr 1e-3 with **cosine decay** to 0 (~13 min on T4). Why decay: each step's gradient is noisy (64 random sequences), so with a fixed lr the weights keep jittering and the loss sits at a noise floor; shrinking the lr lets it settle.

**Results** (`figures/main.png`):
- **Stage (steps 0–~250): plateau at predict-0.** Eval 1.14 → 1.00 by step 200; step-200 per-position curve lies on predict-0 → model outputs ≈ 0, ignores context.
- **Sudden drop (~250–400):** eval 1.00 → 0.52 — starts using context (positions 2–5 first).
- **Slow phase:** 0.35 (1k) → 0.28 (5k) → 0.24 (20k) → 0.23 (40k) → 0.22 (60k) → 0.21 (80k) → **0.210** (100k). Ridge (optimal) 0.191, predict-0 1.019. Gap to optimal 0.019 (was 0.050 at 20k).
- **Converged?** Flat over the last 10k steps (0.2104 → 0.2102), but that is partly forced by lr → 0. Before the decay finished it was still falling ~0.01 per 20k steps → probably not fully converged.
- **Per position (final vs ridge):** equal at positions 1–3; worst at **positions 6–8 (~2× ridge)**, right after the model has seen d = 4 examples, where ridge drops fastest; 1.3× at position 16.
- **Per sequence** (`per_sequence.py`, `figures/per_sequence.png`): per-sequence MSE ranges ~0.02–2; harder when ‖w‖² is large (bigger y → bigger errors) for model and ridge alike. Model is slightly worse across the board (median 0.154 vs 0.136), not much worse on a few.
- **Why the train curve is so noisy:** each step averages 64 sequences from that wide distribution → expected spread std/√64 = 0.192/8 ≈ 0.024, matching the band. Measurement noise, not unstable training (eval on 10k is smooth).
- Never below ridge ✓ (no leak). Train ≈ eval ✓ (fresh data, nothing to overfit).

**Open:** is the end of the curve shaped by the lr schedule? → control run with constant lr for 100k steps.

## Step 9 — learning-rate sweep

**Setup** (`sweep.py`, Colab T4, commit 28df40b): 4 runs, 100k steps, batch 64, width 64, seed 0, same fixed eval set. Three learning rates with cosine decay — 3e-4, 1e-3 (= main run, reused), 3e-3 — plus a control at 1e-3 with a constant learning rate. Figure `figures/lr_sweep.png`.

**Results** (final eval MSE; ridge/optimal 0.191, predict-0 1.019):

| run | final eval |
|---|---|
| lr 3e-4, cosine | 0.217 |
| lr 1e-3, cosine (main) | 0.210 |
| lr 3e-3, cosine | 0.213 |
| lr 1e-3, constant | 0.213 |

**Choice: lr 1e-3, constant.** All four give similar results, so I pick the simplest. Not certain — differences are 0.003–0.007 and I haven't checked seed-to-seed variation.

**Control:** the flat end of the main run is not just the decay — constant lr ends in the same place (0.213 vs 0.210).

**Observations:**
- Every run drops rapidly very early in training.
- There are more stages later on than the initial one: lr 3e-3 sits on a plateau at ~0.30 until ~20k steps, then drops suddenly; the constant-lr run has a sudden drop at ~52k; the main run a kink at ~70k.
- Per position, all runs have the same shape: optimal at positions 1–3, worst at position 7 (~2.1–2.4× ridge); lr 3e-4 is clearly worst at later positions.
- The remaining gap to optimal is not really about tuning the learning rate. Perhaps it needed more training, a larger batch, other hyperparameters tuned, or it is a capacity issue. Not pursuing it further here for now.

**Checkpoints:** in Drive (`MyDrive/empirical-dec/drill02/checkpoints`); local download failed, to fetch later.

## Step 11 — width drill: framing (written before the runs)

**Question:** how does the model's error above optimal shrink as the model gets wider?

**Experiment** (`width_sweep.py`): widths 16, 32, 64, 128 (doubling) × seeds 0, 1 = 8 runs. Everything else fixed: lr 1e-3 constant (step-9 choice), 100k steps, batch 64, 2 layers, 4 heads. Parameters: 7,217 / 26,721 / 102,593 / 401,793. Run on Colab T4, two seeds in parallel.

1. **Quantity:** log(model loss / ridge loss) — scale free; 0 = optimal.
2. **Prediction:** first said it goes to 0 — too strong to check with only 4 widths. New prediction: each run plateaus above optimal, and the plateau height falls as width increases, hopefully as a power law.
   **Model to fit:** log(quantity) against log(parameters), straight line. Since L/L* is close to 1, log(L/L*) ≈ (L − L*)/L*, the relative excess error — so this is fitting relative excess error ∝ parameters^(−α), the standard scaling-law form.
3. **Confounders:** training budget (wider models may need a different number of steps); maybe another developmental change later in training; the learning rate (1e-3 was chosen at width 64, other widths may prefer a different lr).
4. **"No":** the quantity does not decrease as width increases.
5. **Scope:** intended to cover this task, any d, any depth, widths in a geometric progression, ≥100k steps. Not that I will be able to check against this claim — the evidence is this model only (d = 4, depth 2, widths 16–128, 100k steps).

**Loss used:** final eval MSE (fixed 10k seqs), averaged over the 16 positions. Keep in mind: may switch to a running average of the last 10 evals, since the final value bounces (not sure why yet).
