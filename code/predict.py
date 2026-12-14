import argparse
import time
from collections import Counter

import pandas as pd

from gec import MODEL, load_model, predict_batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/test.csv")
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter", default=None, help="LoRA adapter folder or HF repo; omit for the base model")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="only the first N rows, for a quick check")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if args.limit:
        df = df.head(args.limit)
    assert df.id.is_unique

    model, tokenizer = load_model(args.model, adapter=args.adapter)
    started = time.time()
    results = predict_batch(model, tokenizer, df.source.tolist(), batch_size=args.batch_size, log_every=5)
    print(f"generated {len(df)} docs in {time.time() - started:.0f}s")
    print("outcomes:", dict(Counter(status for _, status in results)))

    pd.DataFrame({"id": df.id, "correction": [text for text, _ in results]}).to_csv(args.output, index=False)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
