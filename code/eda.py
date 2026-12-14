import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metric import extract_edits, tokenize


def edit_type(source_tokens, edit):
    start, end, after = edit
    before = source_tokens[start:end]
    tokens = list(before) + list(after)
    if all(not t[0].isalnum() for t in tokens):
        return "punctuation"
    if not before:
        return "insert word"
    if not after:
        return "delete word"
    if len(before) == 1 and len(after) == 1:
        if before[0].lower() == after[0].lower():
            return "case"
        return "replace word"
    return "multi-token"


def describe(df):
    rows = []
    for source, target in zip(df.source, df.target):
        src = tokenize(source)
        edits = extract_edits(src, tokenize(target))
        rows.append({
            "src_chars": len(source),
            "src_tokens": len(src),
            "n_edits": len(edits),
            "types": [edit_type(src, e) for e in edits],
            "pairs": [(" ".join(src[s:e]) or "∅", " ".join(a) or "∅") for s, e, a in edits],
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train.csv")
    parser.add_argument("--test", default="data/test.csv")
    parser.add_argument("--images", default="images")
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Instruct-2507")
    args = parser.parse_args()

    train = pd.read_csv(args.data)
    test = pd.read_csv(args.test)
    stats = describe(train)
    stats["density"] = stats.n_edits / stats.src_tokens

    print(f"train {len(train)} docs, test {len(test)} docs")
    print("corpus:", train.corpus.value_counts().to_dict())
    print("unchanged docs:", int((train.source == train.target).sum()))
    print("duplicate sources:", int(train.source.duplicated().sum()))
    print("\nper document:")
    print(stats[["src_chars", "src_tokens", "n_edits", "density"]].describe().round(3).to_string())

    types = Counter(t for ts in stats.types for t in ts)
    total = sum(types.values())
    print("\nedit types:")
    for name, count in types.most_common():
        print(f"  {name:<14} {count:>6}  {count / total:.1%}")

    pairs = Counter(p for ps in stats.pairs for p in ps)
    print("\nmost common edits:")
    for (before, after), count in pairs.most_common(25):
        print(f"  {count:>5}  {before} -> {after}")

    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
        src_len = np.array([len(tok.encode(t)) for t in train.source])
        tgt_len = np.array([len(tok.encode(t)) for t in train.target])
        test_len = np.array([len(tok.encode(t)) for t in test.source])
        print("\nqwen tokens, train source:", pd.Series(src_len).describe().round(0).to_dict())
        print("qwen tokens, test source:", pd.Series(test_len).describe().round(0).to_dict())
        for limit in (1024, 1536, 2048, 3072):
            fits = ((src_len + tgt_len + 80) <= limit).mean()
            print(f"  pairs that fit in {limit} tokens: {fits:.1%}")
    except Exception as e:
        src_len = test_len = None
        print("tokenizer skipped:", e)

    out = Path(args.images)
    out.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(train.source.str.len(), bins=50, alpha=0.6, label="train")
    axes[0].hist(test.source.str.len(), bins=50, alpha=0.6, label="test")
    axes[0].set_title("Document length, chars")
    axes[0].legend()
    axes[1].hist(stats.n_edits, bins=50)
    axes[1].set_title("Edits per document")
    axes[2].hist(stats.density, bins=50)
    axes[2].set_title("Edits per source token")
    fig.tight_layout()
    fig.savefig(out / "eda_docs.png", dpi=120)

    fig, ax = plt.subplots(figsize=(7, 4))
    names, counts = zip(*types.most_common())
    ax.barh(names[::-1], counts[::-1])
    ax.set_title("Edit types in train")
    fig.tight_layout()
    fig.savefig(out / "eda_edit_types.png", dpi=120)
    print(f"\nplots saved to {out}/")


if __name__ == "__main__":
    main()
