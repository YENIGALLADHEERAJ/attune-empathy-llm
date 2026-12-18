import torch

from emo.modeling import load_kwargs, pick_device


def test_cuda_kwargs_use_4bit_quantization_on_gpu_zero():
    kw = load_kwargs("cuda")
    assert kw["device_map"] == {"": 0}
    assert kw["quantization_config"].load_in_4bit is True
    assert kw["use_kernels"] is False


def test_cpu_kwargs_have_no_quantization_and_use_bf16():
    kw = load_kwargs("cpu")
    assert "quantization_config" not in kw
    assert kw["dtype"] == torch.bfloat16
    assert kw["use_kernels"] is False


def test_pick_device_honours_env_override():
    assert pick_device({"EMO_DEVICE": "cpu"}) == "cpu"
    assert pick_device({"EMO_DEVICE": "cuda"}) == "cuda"


def test_pick_device_default_depends_on_cuda_availability():
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert pick_device({}) == expected
