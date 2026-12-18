import json

import pytest

from emo import runlog
from emo.train_sft import load_examples, validate_config

GOOD = {
    "run_name": "t", "output_root": "runs", "train_file": "data/processed/train.jsonl",
    "val_file": "data/processed/val.jsonl", "epochs": 1, "lr": 1e-4, "lora_r": 8, "lora_alpha": 16,
    "batch_size": 1, "grad_accum": 1, "max_length": 128,
}


def test_config_requires_seed_and_paths_on_E():
    assert validate_config(dict(GOOD)) == GOOD
    with pytest.raises(ValueError, match="E:"):
        validate_config({**GOOD, "output_root": "C:/Users/x/runs"})
    with pytest.raises(ValueError, match="missing"):
        validate_config({k: v for k, v in GOOD.items() if k != "lr"})


def test_run_dir_records_config_and_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "RUNS", tmp_path)
    run_dir = runlog.start_run("demo_seed7", GOOD, 7)
    record = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert record["seed"] == 7
    assert record["lora_r"] == 8
    assert {"data_version", "code_version"} <= set(record)


def test_load_examples_splits_prompt_and_completion(tmp_path):
    row = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                        {"role": "assistant", "content": "emotion: joy"}]}
    path = tmp_path / "x.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    ex = load_examples(path, None, seed=0)[0]
    assert [m["role"] for m in ex["prompt"]] == ["system", "user"]
    assert ex["completion"] == [{"role": "assistant", "content": "emotion: joy"}]
