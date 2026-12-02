# %%

from datasets import load_dataset
import pandas as pd

ds = load_dataset("Anthropic/hh-rlhf")

# %%

df = ds["train"].to_pandas()
assert isinstance(df, pd.DataFrame)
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
mask = df.c_prefix == df.r_prefix
bad = df[~mask]
n_dropped = (~mask).sum()
n_r_longer = (bad.r_prefix.str.len() > bad.c_prefix.str.len()).sum()
print(f"dropped {n_dropped} ({n_dropped / len(df):.2%}), rejected-side: {n_r_longer}")
df = df[mask]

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
