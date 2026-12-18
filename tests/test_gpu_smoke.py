"""GPU smoke tests: confirm CUDA works on the Blackwell GPU and a 4-bit LoRA step fits in 8 GB."""
import math

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.gpu

MODEL = "Qwen/Qwen2.5-3B-Instruct"
VRAM_LIMIT_BYTES = 7.5e9


def test_cuda_available_and_blackwell_kernels():
    assert torch.cuda.is_available()
    assert "5060" in torch.cuda.get_device_name(0)
    a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    assert torch.isfinite(a @ a).all()


def test_qwen_4bit_forward_backward():
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    torch.cuda.reset_peak_memory_stats()
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tok = AutoTokenizer.from_pretrained(MODEL)
    # use_kernels=False: transformers 5 auto-loads Hub kernels (liger) that need triton, which is absent on Windows.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0}, use_kernels=False
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
    )
    ids = tok("I feel really anxious about tomorrow. " * 8, return_tensors="pt").input_ids[:, :64].to("cuda")
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    assert math.isfinite(loss.item())
    assert torch.cuda.max_memory_allocated() < VRAM_LIMIT_BYTES
