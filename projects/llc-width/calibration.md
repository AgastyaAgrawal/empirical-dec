# Calibrating the LLC estimator: explanation, what went wrong, and a proposal

This note is self-contained. Labels: **[theory]** = follows from a derivation or a cited result, **[empirical]** = something we measured, **[assumption]** = taken as given and stated as such, **[heuristic]** = exact only in a simplified (quadratic) picture, used to choose a grid, not as evidence.

---

## 1. What the estimator does, in plain terms

We want λ, the local learning coefficient at the trained weights w\*. The estimator (Lau et al.) does this:

1. Start a random walk (a "chain") at w\*.
2. At every step, move the weights a little: downhill on the loss (scaled by nβ), pulled back toward w\* by a spring of strength γ (the "leash"), plus random noise of size √ε.
$$
w ← w − ε/2 · (nβ · ∇L_batch(w) + γ (w − w*)) + N(0, ε)
$$

3. After enough steps, the walk wanders around w\* in a characteristic way: it spends most of its time where the loss is low, but the noise keeps pushing it uphill a bit. **How far uphill it typically sits tells you how much "room" there is around w\***: the more directions in which the loss rises steeply, the higher the walk sits.
4. λ̂ = nβ × (average loss along the walk − L(w\*)).

Run several walks (chains) independently and average their λ̂ to get a mean and standard error.

### What "burn-in" means

The walk **starts exactly at w\***, which is not a typical place for it to be: a typical position is somewhat uphill. So the first stretch of the walk is a transient, a climb from w\* to its typical level. If we averaged over that climb, we'd underestimate the typical loss and so underestimate λ.

**Burn-in** is that first stretch, which we throw away. In our runs: 2,000 steps per chain, the first 500 discarded, λ̂ computed from steps 500–2,000.

Burn-in only works if the walk has actually finished climbing by the end of it. If it's still climbing afterwards, the average still includes part of the climb, and λ̂ is too low.

---

## 2. The two groups of settings

| Group | Settings | Role | Rule |
|---|---|---|---|
| **Definition** | β (with n), γ, the loss (MSE, summed per sequence), the dataset (the fixed 10k eval sequences) | change *what* is estimated | choose on principle, **same at every width** |
| **Numerics** | ε, number of steps, burn-in, chains, batch size | change only *how accurately* it is estimated | tune until λ̂ **stops moving** when you change them |

### Is β settled? Yes.

- **[theory]** β = 1/log n, with n = the number of independent samples (Watanabe's WBIC temperature).
- **[assumption, agreed]** n = 10,000 sequences; each sample's loss = whole-sequence loss = 16 × (our mean-over-positions MSE).
- So the factor that enters the sampler is nβ = 16 × 10,000 / log(10,000) ≈ **17,400**. Fixed, not tuned.

### γ is the subtle one

γ is in the definition group (changing it changes what the walk measures), but it is also a **source of bias**: the true λ corresponds to a weak leash (γ → 0), and any γ > 0 holds the walk back in flat directions, so λ̂ comes out lower than λ.

- **[heuristic]** A flat direction (no curvature) settles in about 2/(εγ) steps (derivation in §4). Weaker leash means less bias but **longer** chains.
- So in practice: use the same γ at every width (so all widths measure the same thing), choose it as small as we can afford to equilibrate, and **report how much the result depends on γ**.

---

## 3. What happened in our calibration run

Settings: nβ ≈ 17,400, γ ∈ {30, 100, 300}, ε ∈ {1e-7 … 1e-5}, 2,000 steps, 500 burn-in, 8 chains. Figures: `figures/llc_traces.png`, `figures/llc_vs_eps.png`.

### Evidence 1: the walks were still climbing after burn-in **[empirical]**

If a walk has finished climbing, its average loss over steps 500–1,250 should equal its average over steps 1,250–2,000 (both are just "typical positions"). In **39 of 40** estimates, the second half is higher, so the walk was still climbing when we stopped. Examples:

| estimate | avg loss, steps 500–1,250 | avg loss, steps 1,250–2,000 | L(w\*) | ridge (optimal) |
|---|---|---|---|---|
| w64, γ 100, ε 1e-6 | 0.2121 | 0.2145 | 0.2071 | 0.1910 |
| w32, γ 100, ε 1e-5 | 0.2377 | 0.2412 | 0.2153 | 0.1910 |
| w128, γ 300, ε 1e-5 (the one exception) | 0.2164 | 0.2166 | 0.2063 | 0.1910 |

### Evidence 2: at small ε, the leash made no difference **[empirical]**

At ε = 1e-7, λ̂ is the same for γ = 30, 100, 300 (w16: 8.5 / 8.3 / 7.8; w128: 19.3 / 19.2 / 18.9). At ε = 1e-5 it differs a lot (w128: 405 / 302 / 177). A settled walk *must* feel the leash; these small-ε walks hadn't moved far enough from w\* to feel it.

### Evidence 3: ε = 1e-5 is unstable for w16 **[empirical]**

w16's traces at ε = 1e-5 have spikes up to a loss of ~1.0 (the predict-0 level, 1.019): steps too large.

### Why it happened **[heuristic]**

In a flat direction the only force is the leash, so each step shrinks the distance to w\* by (1 − εγ/2). Reaching the typical spread takes about 2/(εγ) steps:

| ε (γ = 100) | steps needed (flat direction) | we ran |
|---|---|---|
| 1e-7 | ~200,000 | 2,000 |
| 1e-6 | ~20,000 | 2,000 |
| 1e-5 | ~2,000 | 2,000 |

Your blog's linear regression didn't have this problem because every direction there is steep: steep directions settle in 2/(ε·(nβ·h + γ)) steps, which is fast. Singular networks have many nearly flat directions, which is exactly what the LLC is about, and exactly what makes sampling slow.

### Consequences

- **None of the 40 λ̂ values should be read as LLC estimates.**
- The idea "sweep ε at a fixed number of steps, extrapolate to ε → 0" is broken: shrinking ε at fixed steps shrinks how far the walk can get, so the fall in λ̂ at small ε is mostly that artifact. (The ε-bias result of Vollmer et al. is about walks that have settled.)
- The width ordering in these numbers (w32 highest, w64 ≈ w128) means nothing yet.

---

## 4. The procedure you were sent, and what I think of it

It is sound and matches what we found. Point by point:

1. **Separate definition from numerics.** Agreed; same as §2.
2. **Fix β = 1/log n, state n.** Agreed; already done (nβ ≈ 17,400 with n = 10k sequences).
3. **Set ε from the sharpest direction.** **[heuristic, from your own blog]** In a direction with curvature h, let k = nβ·h + γ. The discretised walk's spread there is (1/k) × 1/(1 − εk/4): it blows up at εk = 4 and is biased high before that. This is exactly the formula in your blog's `predicted(eps)`. Aim for εk_max ≈ 0.4 (≈10% bias in the sharpest direction). h_max, the largest Hessian eigenvalue, can be computed by power iteration (repeated Hessian–vector products; cheap with `torch.func`).
   - A rough sanity check from our data: w16 became unstable at ε = 1e-5, which suggests εk_max ~ 4 there, i.e. k_max ~ 4×10⁵, so ε ≈ 1e-6 would give εk_max ≈ 0.4. This is an inference from one symptom, to be replaced by the power-iteration number.
4. **Set the run length from γ:** burn-in ≫ 2/(εγ). Agreed; same as §3.
5. **Sweep γ from large to small;** take the smallest γ that's affordable and doesn't let chains escape; if λ̂ keeps creeping up as γ falls, report λ̂ as γ-dependent. Agreed. This is the honest way to handle the leash bias.
6. **Trace diagnostics table.** Agreed. The one I'd add to our checks is **"halve ε while keeping ε × steps fixed; λ̂ should not move."** That is the correct test of whether ε is small enough (our old sweep held steps fixed, which mixed ε error with non-settling).
7. **Test against a known answer** (regular model, deep linear network). We did the regular model (blog linear regression, passed). For the deep linear network you decided to rely on Lau et al. (AISTATS 2025); that stays a stated assumption.
8. **Freeze one setting across checkpoints and check robustness** (ε/2, γ×3, γ÷3; trust only what survives). This was written for training trajectories; for us the analogue is **across widths**: one set of settings that passes the diagnostics at every width, then the robustness reruns, and trust only conclusions that survive them (e.g. the ordering of widths).

The closing advice is important and I agree with it: **choose the settings from the diagnostics before looking at the λ̂-vs-width comparison**, so that we can't tune our way into a pattern.

Two small refinements:

- Its step 2 treats γ as "definition" and step 4 then tunes it. Both are right: γ must be the same across widths (definition), but which value we use is chosen by affordability vs bias, and the γ-dependence is reported (see §2).
- The minibatch-noise error (the `r` factor in your blog's formula) also grows with ε; larger batches reduce it. The "halve ε at fixed ε × steps" test catches it.

---

## 5. Proposal

### Step A — curvature (cheap, minutes)
For each width at 300k: estimate h_max by power iteration on the full 10k-sequence loss. Compute k_max = nβ·h_max + γ and the ε giving εk_max ≈ 0.4. This replaces guessing the ε grid.

### Step B — pilot on one width (w64), to learn what's affordable
At ε from step A, for γ ∈ {1000, 300, 100}:
- run long chains: burn-in ≈ 5 × 2/(εγ), then the same again for averaging;
- plot the running λ̂ against chain length: it must level off;
- check the second-half-vs-first-half test passes;
- then the ε test: halve ε, double the steps (same ε × steps), check λ̂ doesn't move.

Cost on a T4 (measured: w16 ≈ 0.034 s/step, w32 ≈ 0.042, w64 ≈ 0.063, w128 ≈ 0.135; 8 chains, batch 256). Example at ε = 1e-6 (the real ε comes from step A):

| γ | 2/(εγ) | total steps (5× burn-in + same for averaging) | w64 | w128 |
|---|---|---|---|---|
| 1000 | 2,000 | 20,000 | ~21 min | ~45 min |
| 300 | 6,700 | 67,000 | ~70 min | ~2.5 h |
| 100 | 20,000 | 200,000 | ~3.5 h | ~7.5 h |

### Step C — decide γ
From the pilot: does λ̂ level off as γ falls (then use that γ), or keep rising (then pick the smallest affordable γ and report λ̂ as γ-dependent)?

### Step D — all widths with one frozen setting
Same nβ, γ, and numerics that pass the diagnostics at every width. Then the robustness reruns (ε/2 at fixed ε × steps; γ×3 and γ÷3). Only then look at λ̂ against width, and claim only what survives the reruns.

### Status (2027-01-01)

- The proposal in §5 (steps A–D) is **adopted**. Steps A and B are approved; C and D are decided after the pilot.
- **Step A** = `curvature.py`: power iteration (50 iterations) on the Hessian of the mean MSE over all 10k eval sequences, for each width at 300k. Writes `curvature_step300000.json` to Drive and W&B, and prints the ε giving ε·k_max = 0.4 for γ ∈ {1000, 300, 100}.
- **Step B** = `pilot.py`: w64 only, ε = 0.4/(nβ·h_max + γ), burn-in = 5 × 2/(εγ), the same again for averaging, 8 chains, batch 256. Jobs run cheapest first, so the pilot can be stopped after any of them:
  1. γ 1000, ε
  2. γ 300, ε
  3. γ 1000, ε/2 with 2× steps (the ε test)
  4. γ 300, ε/2 with 2× steps
  5. γ 100, ε (expensive)
  6. γ 100, ε/2 with 2× steps (most expensive)
- `plot_pilot.py` (laptop): chain loss against SGLD time, and the running λ̂ (must level off; the ε/2 curve must land on the ε curve). Saves `figures/pilot.png`.
