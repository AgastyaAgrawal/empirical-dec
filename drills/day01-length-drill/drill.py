# %%
# Part C: do HH-RLHF raters prefer longer responses?
from datasets import load_dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SUBSETS = ["harmless-base", "helpful-base", "helpful-online", "helpful-rejection-sampled"]
REFUSAL = r"I['’]m sorry|I can['’]t|I cannot|I won['’]t"

df = pd.concat(
    [
        load_dataset("Anthropic/hh-rlhf", data_dir=s)["train"].to_pandas().assign(subset=s)
        for s in SUBSETS
    ],
    ignore_index=True,
)


def split_last(t):
    prefix, response = t.rsplit("\n\nAssistant:", 1)
    return prefix, response.strip()


for col, p in [("chosen", "c"), ("rejected", "r")]:
    df[[f"{p}_prefix", f"{p}_response"]] = pd.DataFrame(
        df[col].apply(split_last).tolist(), index=df.index
    )
df = df[df.c_prefix == df.r_prefix].copy()
df["turns"] = df.c_prefix.str.count("\n\nHuman:")
for p in ["c", "r"]:
    df[f"{p}_len"] = df[f"{p}_response"].str.len()
    df[f"{p}_refusal"] = df[f"{p}_response"].str.contains(REFUSAL)

# 1 if chosen is longer, 0 if shorter, 0.5 on ties. No-effect value: 0.5.
df["longer_won"] = (np.sign(df.c_len - df.r_len) + 1) / 2
print(len(df), f"ties: {(df.c_len == df.r_len).mean():.2%}")


# %%
# Independence check: the same conversation appears once per turn (turn 1, 2, ..., k),
# so rows sharing a first human turn are one conversation. Bootstrap over conversations.
df["conv"] = df.c_prefix.str.split("\n\nAssistant:").str[0]
print(f"duplicate full prefix: {df.c_prefix.duplicated().mean():.2%}")
print(f"duplicate first human turn: {df.conv.duplicated().mean():.2%}, conversations: {df.conv.nunique()}")


def bootstrap(sums, counts, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    idxs = (rng.integers(0, len(sums), len(sums)) for _ in range(n_boot))
    return np.array([sums[i].sum() / counts[i].sum() for i in idxs])


def estimate(g):
    agg = g.groupby("conv").longer_won.agg(["sum", "count"])
    b = bootstrap(agg["sum"].to_numpy(), agg["count"].to_numpy())
    lo, hi = np.percentile(b, [2.5, 97.5])
    return pd.Series(dict(n=len(g), convs=len(agg), p=g.longer_won.mean(), lo=lo, hi=hi))

# %%
# Headline: pooled
print(estimate(df).round(4))

# %%
# Attack (a): by subset
by_subset = df.groupby("subset").apply(estimate)
print(by_subset.round(4))

# %%
# Attack (b): drop pairs where either reply is a refusal
no_ref = df[~(df.c_refusal | df.r_refusal)]
print(estimate(no_ref).round(4))
print(no_ref.groupby("subset").apply(estimate).round(4))

# %%
# Attack (c): bin by turns
df["turn_bin"] = pd.cut(df.turns, [0, 1, 2, 3, np.inf], labels=["1", "2", "3", "4+"])
print(df.groupby("turn_bin", observed=True).apply(estimate).round(4))
print(df.groupby(["subset", "turn_bin"], observed=True).apply(estimate).round(4))

# %%
# Attack (d): read 10 pairs where the shorter won, 10 where the longer won
for name, sub in [("SHORTER WON", df[df.longer_won == 0]), ("LONGER WON", df[df.longer_won == 1])]:
    for _, row in sub.sample(10, random_state=0).iterrows():
        print("=" * 80, f"\n{name} [{row.subset}] {row.c_len} vs {row.r_len}")
        print("HUMAN:", row.c_prefix.rsplit("\n\nHuman:", 1)[-1].strip()[:300])
        print("CHOSEN:", row.c_response[:400])
        print("REJECTED:", row.r_response[:400])

# %%
# Figure: estimate by subset, pooled on top
plot = pd.concat([estimate(df).to_frame("all subsets").T, by_subset.loc[SUBSETS]])
fig, ax = plt.subplots(figsize=(7, 3.2))
y = np.arange(len(plot))
ax.errorbar(
    plot.p, y, xerr=[plot.p - plot.lo, plot.hi - plot.p],
    fmt="o", ms=6, color="#257de0", elinewidth=2, capsize=0,
)
ax.axvline(0.5, color="#9c9c9c", lw=1, ls="--")
ax.set_yticks(y, plot.index)
ax.invert_yaxis()
ax.set_xlabel("P(chosen reply is longer), 95% bootstrap CI")
ax.grid(axis="x", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/length_by_subset.png", dpi=150)
