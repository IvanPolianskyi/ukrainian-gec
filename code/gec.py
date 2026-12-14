import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"

SYSTEM = (
    "Ти коректор українських текстів. Виправ лише граматичні, орфографічні та "
    "пунктуаційні помилки. Збережи зміст, стиль і поділ на абзаци. "
    "Якщо помилок немає, поверни текст без змін. Виведи лише повний виправлений текст."
)


def make_prompt(tokenizer, text):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": text},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)


def load_model(adapter=None, model_name=MODEL):
    revision = REVISION if model_name == MODEL else None
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, dtype=torch.bfloat16, device_map="cuda"
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    return model, tokenizer


@torch.no_grad()
def correct(model, tokenizer, texts, batch_size=8):
    prompts = [make_prompt(tokenizer, t) for t in texts]
    # short texts together so there is less padding
    order = sorted(range(len(texts)), key=lambda i: len(prompts[i]))
    results = list(texts)
    failed = 0

    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        width = max(len(prompts[i]) for i in idx)
        ids = [[tokenizer.pad_token_id] * (width - len(prompts[i])) + prompts[i] for i in idx]
        mask = [[0] * (width - len(prompts[i])) + [1] * len(prompts[i]) for i in idx]
        out = model.generate(
            input_ids=torch.tensor(ids, device=model.device),
            attention_mask=torch.tensor(mask, device=model.device),
            max_new_tokens=2 * width,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        for i, tokens in zip(idx, out[:, width:].tolist()):
            if tokenizer.eos_token_id not in tokens and tokenizer.pad_token_id not in tokens:
                failed += 1  # ran out of tokens, keep the original
                continue
            text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
            if text:
                results[i] = text
        print(f"{min(b + batch_size, len(order))}/{len(order)}", flush=True)

    if failed:
        print(f"{failed} texts hit the length limit and were left unchanged")
    return results
