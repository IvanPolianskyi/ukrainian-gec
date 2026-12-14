import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train.csv")
    parser.add_argument("--val-size", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ids", default="code/splits/val_ids.txt")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    ids_path = Path(args.ids)

    if ids_path.exists():
        val_ids = set(ids_path.read_text(encoding="utf-8").split())
    else:
        # stratify by length so long documents show up in validation too
        bucket = pd.qcut(df.source.str.len(), 5, labels=False)
        frac = args.val_size / len(df)
        val = df.groupby(bucket, group_keys=False).sample(frac=frac, random_state=args.seed)
        val_ids = set(val.id)
        ids_path.parent.mkdir(parents=True, exist_ok=True)
        ids_path.write_text("\n".join(sorted(val_ids)) + "\n", encoding="utf-8")

    is_val = df.id.isin(val_ids)
    out = Path(args.data).parent
    df[~is_val].to_csv(out / "train_split.csv", index=False)
    df[is_val].to_csv(out / "val.csv", index=False)
    print(f"train_split {int((~is_val).sum())} | val {int(is_val.sum())}")
    print("val chars:", df[is_val].source.str.len().describe().round(0).to_dict())


if __name__ == "__main__":
    main()
