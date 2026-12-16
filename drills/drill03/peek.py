import sys
import pandas as pd

d = pd.read_json("drills/drill03/data/sample.jsonl", lines=True)
for _, r in d[d.subset == sys.argv[1]].sample(int(sys.argv[2])).iterrows():
    print(r.conversation.strip(), "\n\n--- CHOSEN:", r.chosen, "\n\n--- REJECTED:", r.rejected, "\n" + "=" * 80)
