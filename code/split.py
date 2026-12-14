import os

import pandas as pd

VAL_SIZE = 150
IDS_FILE = "code/splits/val_ids.txt"

df = pd.read_csv("data/train.csv")

if os.path.exists(IDS_FILE):
    val_ids = open(IDS_FILE, encoding="utf-8").read().split()
else:
    # sample from each length bucket so long texts also get into val
    bucket = pd.qcut(df.source.str.len(), 5, labels=False)
    val = df.groupby(bucket).sample(frac=VAL_SIZE / len(df), random_state=42)
    val_ids = sorted(val.id)
    os.makedirs(os.path.dirname(IDS_FILE), exist_ok=True)
    with open(IDS_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(val_ids) + "\n")

is_val = df.id.isin(val_ids)
df[~is_val].to_csv("data/train_split.csv", index=False)
df[is_val].to_csv("data/val.csv", index=False)
print("train", (~is_val).sum(), "val", is_val.sum())
