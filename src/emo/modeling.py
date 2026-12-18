"""Load Qwen2.5-3B-Instruct in 4-bit (optionally with a LoRA adapter) and generate in batches."""
from __future__ import annotations

from typing import Any

import torch

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"


def load_model(adapter_dir: str | None = None) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tok = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    # use_kernels=False: transformers 5 auto-loads Hub kernels that need triton (absent on Windows).
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb, device_map={"": 0}, use_kernels=False
    )
    if adapter_dir:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model, tok


@torch.no_grad()
def generate_batch(
    model: Any,
    tok: Any,
    prompts: list[list[dict[str, str]]],
    max_new_tokens: int,
    batch_size: int = 8,
    do_sample: bool = False,
) -> list[str]:
    """Chat-template each prompt (list of messages) and decode only the newly generated text."""
    outputs: list[str] = []
    for i in range(0, len(prompts), batch_size):
        texts = [
            tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
            for m in prompts[i : i + batch_size]
        ]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=tok.pad_token_id,
        )
        new = gen[:, enc["input_ids"].shape[1] :]
        outputs.extend(tok.batch_decode(new, skip_special_tokens=True))
    return outputs
