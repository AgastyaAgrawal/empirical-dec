# %%

from datasets import load_dataset
import pandas as pd

ds = load_dataset("Anthropic/hh-rlhf")

# %%

SUBSETS = ["harmless-base", "helpful-base", "helpful-online", "helpful-rejection-sampled"]
df = pd.concat(
    [
        load_dataset("Anthropic/hh-rlhf", data_dir=s)["train"].to_pandas().assign(subset=s)
        for s in SUBSETS
    ],
    ignore_index=True,
)
assert len(df) == len(ds["train"])
print(df.subset.value_counts())
print(df.shape)
print(df.columns.tolist())

# %%

for i in df.sample(3, random_state=0).index:
    print("=" * 80, "\nCHOSEN:\n", df.loc[i, "chosen"])
    print("=" * 80, "\nREJECTED:\n", df.loc[i, "rejected"])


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


df = parse(df)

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


df = drop_mismatched(df)

# %%
REFUSAL = r"I['’]m sorry|I can['’]t|I cannot|I won['’]t"


def add_features(df):
    df["turns"] = df["c_prefix"].str.count("\n\nHuman:")
    for p in ["c", "r"]:
        df[f"{p}_len"] = df[f"{p}_response"].str.len()
        df[f"{p}_refusal"] = df[f"{p}_response"].str.contains(REFUSAL, regex=True)
    return df


df = add_features(df)

# %%
# Check: naive vs curly-aware regex
naive = r"I'm sorry|I can't|I cannot|I won't"
for p in ["c", "r"]:
    n_naive = df[f"{p}_response"].str.contains(naive, regex=True).sum()
    n_fixed = df[f"{p}_refusal"].sum()
    print(
        f"{p}: naive {n_naive}, fixed {n_fixed}, missed {n_fixed - n_naive} ({1 - n_naive / n_fixed:.1%})"
    )

for t in df[df.c_refusal].sample(3, random_state=0).c_response:
    print("=" * 80, "\n", t)

# %%
# Step 4: per-subset summary
summary = df.groupby("subset").agg(
    n=("turns", "size"),
    turns=("turns", "mean"),
    c_len=("c_len", "median"),
    r_len=("r_len", "median"),
    c_refusal=("c_refusal", "mean"),
    r_refusal=("r_refusal", "mean"),
)
print(summary.round(3))

# %%
# Step 5: bootstrap
import numpy as np
import matplotlib.pyplot as plt


def bootstrap(x, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    return np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n_boot)])


rows = []
for s, g in df.groupby("subset"):
    c, r = g.c_refusal.to_numpy(float), g.r_refusal.to_numpy(float)
    for stat, x in [("c_refusal", c), ("r_refusal", r), ("diff", c - r)]:
        b = bootstrap(x)
        lo, hi = np.percentile(b, [2.5, 97.5])
        rows.append(dict(subset=s, stat=stat, point=x.mean(), boot_mean=b.mean(), lo=lo, hi=hi))
res = pd.DataFrame(rows)
print(res.round(4))

# %%
# Step 6: figure
fig, ax = plt.subplots(figsize=(7, 3.5))
y = np.arange(len(SUBSETS))
for k, (stat, label, color) in enumerate(
    [("c_refusal", "chosen", "#257de0"), ("r_refusal", "rejected", "#f47230")]
):
    d = res[res.stat == stat].set_index("subset").loc[SUBSETS]
    ax.errorbar(
        d.point * 100, y + (k - 0.5) * 0.25,
        xerr=[(d.point - d.lo) * 100, (d.hi - d.point) * 100],
        fmt="o", ms=6, color=color, elinewidth=2, capsize=0, label=label,
    )
ax.set_yticks(y, SUBSETS)
ax.invert_yaxis()
ax.set_xlabel("refusal rate (%), 95% bootstrap CI")
ax.grid(axis="x", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("../log/day01_refusal.png", dpi=150)
