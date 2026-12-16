# %%
import pandas as pd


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
