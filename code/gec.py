import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"

SYSTEM = (
    "Ти коректор українських текстів. Виправ лише граматичні, орфографічні та "
    "пунктуаційні помилки. Збережи зміст, стиль і поділ на абзаци. "
    "Якщо помилок немає, поверни текст без змін. Виведи лише повний виправлений текст."
)


def encode_prompt(tokenizer, source, system=SYSTEM):
    messages = [{"role": "system", "content": system}, {"role": "user", "content": source}]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)


def load_model(model_name=MODEL, adapter=None):
    revision = REVISION if model_name == MODEL else None
    tokenizer = AutoTokenizer.from_pretrained(adapter or model_name, revision=None if adapter else revision)
    bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, torch_dtype=torch.bfloat16 if bf16 else torch.float16,
        device_map={"": 0}, attn_implementation="sdpa",
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    model.eval()
    return model, tokenizer


def predict_batch(model, tokenizer, sources, system=SYSTEM, max_new_tokens=3072,
                  context_limit=8192, batch_size=4, log_every=0):
    prompts = [encode_prompt(tokenizer, s, system) for s in sources]
    if any(len(p) >= context_limit for p in prompts):
        raise ValueError("An input exceeds the inference context budget.")
    budgets = [min(context_limit - len(p), max_new_tokens) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    device = model.get_input_embeddings().weight.device
    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [tokenizer.eos_token_id])
    results = [None] * len(prompts)

    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        width = max(len(prompts[i]) for i in indices)
        padding = [width - len(prompts[i]) for i in indices]
        input_ids = torch.tensor([[tokenizer.pad_token_id] * pad + prompts[i]
                                  for i, pad in zip(indices, padding)], device=device)
        attention = torch.tensor([[0] * pad + [1] * (width - pad) for pad in padding], device=device)
        # an edited text is never much longer than its source
        limit = max(min(budgets[i], 2 * len(prompts[i]) + 64) for i in indices)
        with torch.inference_mode():
            outputs = model.generate(
                input_ids=input_ids, attention_mask=attention, do_sample=False,
                max_new_tokens=limit, use_cache=True, pad_token_id=tokenizer.pad_token_id,
            )[:, width:].tolist()
        for i, tokens in zip(indices, outputs):
            eos_index = next((k for k, t in enumerate(tokens) if t in stop_ids), None)
            if eos_index is None:
                results[i] = (sources[i], "copy_on_generation_limit")
                continue
            text = tokenizer.decode(tokens[:eos_index], skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False).strip()
            results[i] = (text, "generated") if text else (sources[i], "copy_on_empty_output")
        if log_every and (start // batch_size) % log_every == 0:
            print(f"  {min(start + batch_size, len(order))}/{len(order)} done", flush=True)
    return results
