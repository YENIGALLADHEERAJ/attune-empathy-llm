"""Baseline: DistilBERT classifier fine-tuned on the same GoEmotions subset the LLM sees. Model chosen on validation."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from emo import runlog
from emo.labels import EMOTIONS
from emo.metrics import emotion_scores, mean_std

CHECKPOINT = "distilbert-base-uncased"
PROCESSED = runlog.ROOT / "data" / "processed"


def config_for(checkpoint: str) -> dict:
    """Same recipe for every encoder except the learning rate: RoBERTa is usually trained at about 2e-5."""
    lr = 2e-5 if "roberta" in checkpoint else 5e-5
    return {"checkpoint": checkpoint, "epochs": 4, "lr": lr, "batch_size": 32, "max_len": 64}


def tag_for(checkpoint: str) -> str:
    """Run-folder prefix. DistilBERT keeps "clf" so the runs already on disk stay valid."""
    return "clf" if "distilbert" in checkpoint else checkpoint.split("/")[-1].split("-")[0]


CONFIG = config_for(CHECKPOINT)


def load_split(name: str) -> tuple[list[str], list[str]]:
    rows = [json.loads(line) for line in (PROCESSED / name).read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["source"] == "goemotions"]
    return [r["messages"][1]["content"] for r in rows], [r["label"] for r in rows]


def _batches(tok, texts: list[str], labels: list[int] | None, bs: int, shuffle: bool):
    idx = list(range(len(texts)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        sel = idx[i : i + bs]
        enc = tok([texts[j] for j in sel], truncation=True, max_length=CONFIG["max_len"], padding=True, return_tensors="pt")
        if labels is not None:
            enc["labels"] = torch.tensor([labels[j] for j in sel])
        yield {k: v.to("cuda") for k, v in enc.items()}


@torch.no_grad()
def predict(model, tok, texts: list[str]) -> list[str]:
    model.eval()
    out: list[str] = []
    for batch in _batches(tok, texts, None, 128, False):
        out.extend(EMOTIONS[i] for i in model(**batch).logits.argmax(-1).tolist())
    return out


def run(seed: int, checkpoint: str = CHECKPOINT) -> dict:
    cfg = config_for(checkpoint)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    run_dir = runlog.start_run(f"{tag_for(checkpoint)}_seed{seed}", cfg, seed)
    l2i = {l: i for i, l in enumerate(EMOTIONS)}
    tr_x, tr_y = load_split("train.jsonl")
    va_x, va_y = load_split("val.jsonl")
    te_x, te_y = load_split("test.jsonl")
    tok = AutoTokenizer.from_pretrained(checkpoint)
    # use_kernels=False: transformers 5 would fetch and run Hub kernel code (needs trust_remote_code); never do that.
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, num_labels=len(EMOTIONS), use_kernels=False
    ).to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    best_f1, best_state = -1.0, None
    for _ in range(cfg["epochs"]):
        model.train()
        for batch in _batches(tok, tr_x, [l2i[y] for y in tr_y], cfg["batch_size"], True):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
        f1 = emotion_scores(va_y, predict(model, tok, va_x))["macro_f1"]
        if f1 > best_f1:  # select the epoch on validation only, never on test
            best_f1 = f1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    metrics = {**emotion_scores(te_y, predict(model, tok, te_x)), "val_macro_f1": best_f1}
    runlog.write_metrics(run_dir, metrics)
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    args = ap.parse_args()
    results = [run(s, args.checkpoint) for s in args.seeds]
    mean, std = mean_std([r["macro_f1"] for r in results])
    summary = {"checkpoint": args.checkpoint, "macro_f1_mean": mean, "macro_f1_std": std, "per_seed": results}
    Path(runlog.RUNS / f"{tag_for(args.checkpoint)}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
