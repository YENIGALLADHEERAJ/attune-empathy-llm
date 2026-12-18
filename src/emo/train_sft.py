"""QLoRA supervised fine-tuning of Qwen2.5-3B-Instruct on data/processed/train.jsonl (completion-only loss)."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import yaml

from emo import runlog

REQUIRED = ("run_name", "output_root", "train_file", "val_file", "epochs", "lr", "lora_r", "lora_alpha",
            "batch_size", "grad_accum", "max_length")


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else runlog.ROOT / p


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fail fast on missing keys or paths outside E: (C: is space-limited)."""
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"config is missing keys: {missing}")
    for key in ("output_root", "train_file", "val_file"):
        if resolve(cfg[key]).drive.upper() != "E:":
            raise ValueError(f"{key} must be on E:, got {cfg[key]}")
    return cfg


def load_config(path: str) -> dict[str, Any]:
    return validate_config(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def load_examples(path: Path, limit: int | None, seed: int) -> list[dict[str, Any]]:
    """Prompt = system+user messages, completion = assistant message (loss only on the completion)."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    random.Random(seed).shuffle(rows)
    if limit:
        rows = rows[:limit]
    return [{"prompt": r["messages"][:2], "completion": r["messages"][2:]} for r in rows]


def main(config_path: str, seed: int) -> str:
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    from emo.modeling import MODEL_ID, load_model

    cfg = load_config(config_path)
    run_id = f"{cfg['run_name']}_seed{seed}"
    run_dir = runlog.start_run(run_id, {**cfg, "model": MODEL_ID}, seed)
    train = Dataset.from_list(load_examples(resolve(cfg["train_file"]), cfg.get("max_train_examples"), seed))
    val = Dataset.from_list(load_examples(resolve(cfg["val_file"]), cfg.get("max_val_examples", 400), seed))

    model, tok = load_model()
    model.config.use_cache = False
    args = SFTConfig(
        output_dir=str(run_dir / "checkpoints"),
        num_train_epochs=cfg["epochs"],
        max_steps=cfg.get("max_steps", -1),
        learning_rate=cfg["lr"],
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # transformers 5: a float below 1 is a fraction of total steps
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=True,
        max_length=cfg["max_length"],
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=cfg.get("eval_steps", 250),
        save_strategy="steps",
        save_steps=cfg.get("save_steps", 500),
        save_total_limit=2,
        seed=seed,
        report_to="none",
    )
    lora = LoraConfig(
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.05,
        target_modules="all-linear", task_type="CAUSAL_LM",
    )
    trainer = SFTTrainer(
        model=model, args=args, train_dataset=train, eval_dataset=val,
        processing_class=tok, peft_config=lora,
    )
    start = time.time()
    trainer.train()
    trainer.save_model(str(run_dir / "adapter"))
    import torch

    stats = {
        "wall_clock_s": round(time.time() - start, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "train_examples": len(train),
        "log_history": trainer.state.log_history,
    }
    (run_dir / "train_log.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return str(run_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/qlora_base.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=None, help="override for a short dry run")
    ap.add_argument("--max-train-examples", type=int, default=None)
    a = ap.parse_args()
    if a.max_steps is not None or a.max_train_examples is not None:
        cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
        if a.max_steps is not None:
            cfg["max_steps"] = a.max_steps
            cfg["run_name"] += "_dry"
        if a.max_train_examples is not None:
            cfg["max_train_examples"] = a.max_train_examples
        tmp = Path(runlog.RUNS) / "_tmp_config.yaml"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        a.config = str(tmp)
    print(main(a.config, a.seed))
