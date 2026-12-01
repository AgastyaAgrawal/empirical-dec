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
