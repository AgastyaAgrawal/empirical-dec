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
