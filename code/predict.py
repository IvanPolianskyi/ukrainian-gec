import argparse

import pandas as pd

from gec import correct, load_model

parser = argparse.ArgumentParser()
parser.add_argument("--input", default="data/test.csv")
parser.add_argument("--output", default="submission.csv")
parser.add_argument("--adapter", default=None)
parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
parser.add_argument("--n", type=int, default=None)
args = parser.parse_args()

df = pd.read_csv(args.input)
if args.n:
    df = df.head(args.n)

model, tokenizer = load_model(args.adapter, args.model)
df["correction"] = correct(model, tokenizer, df.source.tolist())
df[["id", "correction"]].to_csv(args.output, index=False)
print("saved", args.output)
