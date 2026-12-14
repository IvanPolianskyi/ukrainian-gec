import argparse
import csv
from pathlib import Path

import pandas as pd

from metric import score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pred")
    parser.add_argument("--gold", default="data/val.csv")
    parser.add_argument("--name", default=None)
    parser.add_argument("--log", default="results/val_scores.csv")
    args = parser.parse_args()

    gold = pd.read_csv(args.gold)
    pred = pd.read_csv(args.pred, keep_default_na=False)
    df = gold.merge(pred, on="id", how="inner")
    if len(df) < len(gold):
        print(f"warning: scoring only {len(df)} of {len(gold)} docs")

    result = score(df.source, df.target, df.correction)
    unchanged = (df.correction.str.strip() == df.source.str.strip()).mean()
    print(f"F1 {result['f1']:.4f} | P {result['precision']:.4f} | R {result['recall']:.4f} "
          f"| tp {result['tp']} fp {result['fp']} fn {result['fn']} | unchanged {unchanged:.1%}")

    if args.name:
        log = Path(args.log)
        log.parent.mkdir(exist_ok=True)
        new = not log.exists()
        with log.open("a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["name", "n_docs", "f1", "precision", "recall", "tp", "fp", "fn"])
            writer.writerow([args.name, len(df), round(result["f1"], 4), round(result["precision"], 4),
                             round(result["recall"], 4), result["tp"], result["fp"], result["fn"]])


if __name__ == "__main__":
    main()
