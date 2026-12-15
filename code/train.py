import argparse
import math

import pandas as pd
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed)

from gec import MODEL, REVISION, make_prompt

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/train_split.csv")
parser.add_argument("--out", default="checkpoints/lora")
parser.add_argument("--epochs", type=float, default=1)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--rank", type=int, default=16)
parser.add_argument("--max-len", type=int, default=3072)
parser.add_argument("--qlora", action="store_true")
parser.add_argument("--split-long", action="store_true", help="cut too long docs by paragraphs instead of skipping them")
args = parser.parse_args()

set_seed(42)
tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)

def make_example(src, tgt):
    prompt = make_prompt(tokenizer, src)
    answer = tokenizer.encode(tgt, add_special_tokens=False) + [tokenizer.eos_token_id]
    # loss only on the answer
    return {"input_ids": prompt + answer, "labels": [-100] * len(prompt) + answer}


def split_by_paragraphs(src, tgt):
    src_lines, tgt_lines = src.split("\n"), tgt.split("\n")
    if len(src_lines) != len(tgt_lines):
        return []
    parts, start = [], 0
    while start < len(src_lines):
        end = start + 1
        if len(make_example(src_lines[start], tgt_lines[start])["input_ids"]) > args.max_len:
            return []
        # add paragraphs while the chunk still fits
        while end < len(src_lines):
            ex = make_example("\n".join(src_lines[start:end + 1]), "\n".join(tgt_lines[start:end + 1]))
            if len(ex["input_ids"]) > args.max_len:
                break
            end += 1
        parts.append(make_example("\n".join(src_lines[start:end]), "\n".join(tgt_lines[start:end])))
        start = end
    return parts


df = pd.read_csv(args.data)
examples, skipped = [], 0
for src, tgt in zip(df.source, df.target):
    ex = make_example(src, tgt)
    if len(ex["input_ids"]) <= args.max_len:
        examples.append(ex)
    elif args.split_long and (parts := split_by_paragraphs(src, tgt)):
        examples.extend(parts)
    else:
        skipped += 1
print(f"{len(examples)} examples, {skipped} too long docs skipped")

quant = None
if args.qlora:
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, revision=REVISION, dtype=torch.bfloat16, quantization_config=quant, device_map="cuda"
)
model.config.use_cache = False
if args.qlora:
    model = prepare_model_for_kbit_training(model)

lora = LoraConfig(
    r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()

steps = math.ceil(len(examples) / 8 * args.epochs)
training_args = TrainingArguments(
    output_dir=args.out,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=args.lr,
    lr_scheduler_type="cosine",
    warmup_steps=math.ceil(0.03 * steps),
    bf16=True,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=10,
    save_strategy="no",
    report_to="none",
)
trainer = Trainer(model=model, args=training_args, train_dataset=examples,
                  data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8))
trainer.train()

trainer.save_model(args.out)
tokenizer.save_pretrained(args.out)
pd.DataFrame(trainer.state.log_history).to_csv(f"{args.out}/log.csv", index=False)
