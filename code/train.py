import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed)

from gec import MODEL, REVISION, SYSTEM, encode_prompt


def build_examples(tokenizer, df, max_tokens, system):
    examples, skipped = [], 0
    for source, target in zip(df.source, df.target):
        prompt = encode_prompt(tokenizer, source, system)
        answer = tokenizer.encode(target, add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(prompt) + len(answer) > max_tokens:
            skipped += 1
            continue
        examples.append({"input_ids": prompt + answer, "labels": [-100] * len(prompt) + answer})
    return examples, skipped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train_split.csv")
    parser.add_argument("--output", default="checkpoints/lora")
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--qlora", action="store_true", help="load the base model in 4 bit")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    tokenizer.padding_side = "right"

    df = pd.read_csv(args.train)
    examples, skipped = build_examples(tokenizer, df, args.max_tokens, SYSTEM)
    print(f"train examples {len(examples)} | skipped as too long {skipped}")

    bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if bf16 else torch.float16
    quant = None
    if args.qlora:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=dtype, quantization_config=quant,
        device_map={"": 0}, attn_implementation="sdpa",
    )
    model.config.use_cache = False
    if args.qlora:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.print_trainable_parameters()

    trainer = Trainer(
        model=model,
        train_dataset=examples,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
        args=TrainingArguments(
            output_dir=args.output, num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size, gradient_accumulation_steps=args.grad_accum,
            optim="adamw_torch", learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=0.03,
            bf16=bf16, fp16=not bf16, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=10, save_strategy="no", report_to="none", seed=args.seed,
        ),
    )
    trainer.train()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)

    out = Path(args.output)
    (out / "train_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    pd.DataFrame(trainer.state.log_history).to_csv(out / "log_history.csv", index=False)
    print(f"saved adapter to {out.resolve()}")


if __name__ == "__main__":
    main()
