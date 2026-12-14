import os
import sys

import pandas as pd

from metric import score

pred_file = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else None

val = pd.read_csv("data/val.csv")
pred = pd.read_csv(pred_file, keep_default_na=False)
df = val.merge(pred, on="id")
if len(df) < len(val):
    print(f"only {len(df)} of {len(val)} docs have predictions")

res = score(df.source, df.target, df.correction)
print(f"F1 {res['f1']:.4f} | P {res['precision']:.4f} | R {res['recall']:.4f} "
      f"| tp {res['tp']} fp {res['fp']} fn {res['fn']}")

if name:
    os.makedirs("results", exist_ok=True)
    log = "results/val_scores.csv"
    row = pd.DataFrame([{"name": name, "docs": len(df), **res}])
    row.to_csv(log, mode="a", header=not os.path.exists(log), index=False)
