from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from transformers import AutoTokenizer

from metric import extract_edits, tokenize

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
print("train", len(train), "test", len(test))
print("corpus:", train.corpus.value_counts().to_dict())
print("source == target:", (train.source == train.target).sum())


def edit_type(before, after):
    if all(not t[0].isalnum() for t in before + after):
        return "punctuation"
    if not before:
        return "insert word"
    if not after:
        return "delete word"
    if len(before) == 1 and len(after) == 1:
        return "case" if before[0].lower() == after[0].lower() else "replace word"
    return "multi-token"


n_edits, n_tokens = [], []
types, pairs = Counter(), Counter()
for src, tgt in zip(train.source, train.target):
    src_tok = tokenize(src)
    edits = extract_edits(src_tok, tokenize(tgt))
    n_edits.append(len(edits))
    n_tokens.append(len(src_tok))
    for start, end, after in edits:
        before = src_tok[start:end]
        types[edit_type(list(before), list(after))] += 1
        pairs[(" ".join(before) or "∅", " ".join(after) or "∅")] += 1

stats = pd.DataFrame({"chars": train.source.str.len(), "tokens": n_tokens, "edits": n_edits})
stats["edits_per_token"] = stats.edits / stats.tokens
print(stats.describe().round(3))

total = sum(types.values())
print("\nedit types:")
for t, c in types.most_common():
    print(f"  {t:<14} {c:>6}  {c / total:.1%}")

print("\ntop edits:")
for (a, b), c in pairs.most_common(25):
    print(f"  {c:>5}  {a} -> {b}")

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
src_len = train.source.map(lambda t: len(tok.encode(t)))
tgt_len = train.target.map(lambda t: len(tok.encode(t)))
print("\nqwen tokens train:", src_len.describe().round(0).to_dict())
print("qwen tokens test:", test.source.map(lambda t: len(tok.encode(t))).describe().round(0).to_dict())
for limit in [1024, 2048, 3072]:
    # ~80 tokens go to the system prompt and chat template
    print(f"fit in {limit}: {(src_len + tgt_len + 80 <= limit).mean():.1%}")

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist(train.source.str.len(), bins=50, alpha=0.6, label="train")
ax[0].hist(test.source.str.len(), bins=50, alpha=0.6, label="test")
ax[0].set_title("Document length, chars")
ax[0].legend()
ax[1].hist(stats.edits, bins=50)
ax[1].set_title("Edits per document")
ax[2].hist(stats.edits_per_token, bins=50)
ax[2].set_title("Edits per token")
plt.tight_layout()
plt.savefig("images/eda_docs.png", dpi=120)

plt.figure(figsize=(7, 4))
names = [t for t, _ in types.most_common()][::-1]
plt.barh(names, [types[t] for t in names])
plt.title("Edit types in train")
plt.tight_layout()
plt.savefig("images/eda_edit_types.png", dpi=120)
