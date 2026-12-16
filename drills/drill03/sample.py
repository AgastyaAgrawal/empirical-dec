# %%
from datasets import load_dataset
import pandas as pd

SUBSETS = ["helpful-base"]
N_PER_SUBSET = 300
SEED = 0


# %%
def split_last(t):
    parts = t.rsplit("\n\nAssistant:", 1)
    if len(parts) == 1:
        return t, ""
    prefix, response = parts
    return prefix, response.strip()


# %%
# Parsing the df.
def parse(df):
    for col, p in [("chosen", "c"), ("rejected", "r")]:
        pairs = df[col].apply(split_last)
        df[[f"{p}_prefix", f"{p}_response"]] = pd.DataFrame(
            pairs.tolist(), index=df.index
        )
    return df



# %%
# Check
def drop_mismatched(df):
    mask = df.c_prefix == df.r_prefix
    bad = df[~mask]
    n_dropped = (~mask).sum()
    n_r_longer = (bad.r_prefix.str.len() > bad.c_prefix.str.len()).sum()
    print(f"dropped {n_dropped} ({n_dropped / len(df):.2%}), rejected-side: {n_r_longer}")
    print(bad.subset.value_counts())
    return df[mask].copy()



# %%
df = pd.concat(
    [
        load_dataset("Anthropic/hh-rlhf", data_dir=s)["train"].to_pandas().assign(subset=s)
        for s in SUBSETS
    ],
    ignore_index=True,
)
df = drop_mismatched(parse(df))
df["c_len"] = df.c_response.str.len()
df["r_len"] = df.r_response.str.len()
print(df.groupby("subset")[["c_len", "r_len"]].describe(percentiles=[0.5, 0.9, 0.99]).T)

# %%
MAX_LEN = 1500
keep = (df[["c_len", "r_len"]].min(axis=1) > 0) & (df[["c_len", "r_len"]].max(axis=1) <= MAX_LEN) & (df.c_response != df.r_response)
print(f"dropped {(~keep).sum()} of {len(df)} (empty, identical, or reply > {MAX_LEN} chars)")
sample = (
    df[keep]
    .groupby("subset")
    .sample(N_PER_SUBSET, random_state=SEED)
    .reset_index(names="orig_idx")
    [["orig_idx", "subset", "c_prefix", "c_response", "r_response", "c_len", "r_len"]]
    .rename(columns={"c_prefix": "conversation", "c_response": "chosen", "r_response": "rejected"})
)
sample.to_json("drills/drill03/data/sample.jsonl", orient="records", lines=True)
print(sample.groupby("subset")[["c_len", "r_len"]].median())

# %%
import numpy as np
import matplotlib.pyplot as plt

bins = np.logspace(0, np.log10(df[["c_len", "r_len"]].max().max()), 45)
fig, axes = plt.subplots(1, len(SUBSETS), figsize=(5 * len(SUBSETS), 3.5), sharey=True, squeeze=False)
shown = df[(df[["c_len", "r_len"]].min(axis=1) > 0) & (df.c_response != df.r_response)]
for ax, (s, g) in zip(axes[0], shown.groupby("subset")):
    for col, label, color in [("c_len", "chosen", "#257de0"), ("r_len", "rejected", "#f47230")]:
        ax.hist(g[col], bins=bins, weights=np.full(len(g), 1 / len(g)), histtype="step", lw=2, color=color, label=f"{label} (median {g[col].median():.0f})")
    n_cut = (g[["c_len", "r_len"]].max(axis=1) > MAX_LEN).sum()
    ax.axvspan(MAX_LEN, bins[-1], color="0.85", zorder=0)
    ax.axvline(MAX_LEN, color="0.4", ls="--", lw=1)
    ax.text(MAX_LEN * 1.05, 0.075, f"cut: either\nreply > {MAX_LEN}\n{n_cut} pairs", fontsize=8, color="0.3", va="top")
    ax.set(xscale="log", title=s, xlabel="reply length (chars)")
    ax.legend(frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
axes[0, 0].set_ylabel("fraction of replies")
fig.tight_layout()
fig.savefig("drills/drill03/figures/reply_lengths.png", dpi=150)
