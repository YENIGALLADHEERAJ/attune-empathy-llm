# Results

All numbers below were produced by this repository's code on one RTX 5060 Laptop (8 GB). Label: **reproduced**
(we ran it). Test set: 2,000 single-label GoEmotions test messages (fixed seed 42, see `data/processed/manifest.json`
after running `scripts/build_data.py`).

## Emotion recognition (GoEmotions test, 28 labels)

| System | Macro-F1 | Notes |
|---|---|---|
| DistilBERT fine-tuned on the same 8,000-message subset | 0.417 ± 0.011 (3 seeds) | best epoch chosen on validation |
| Untuned Qwen2.5-3B-Instruct, zero-shot | 0.220 (1 run) | accuracy 0.206; 511 of 2,000 outputs had no parseable label (counted wrong) |
| Attune (QLoRA fine-tune) | pending | filled in when the evaluation has run |

## Reply quality (200 EmpatheticDialogues test prompts)

Pending: blind pairwise comparison of Attune against the untuned model, each pair judged twice with the order
swapped (disagreement counts as a tie), plus 50 pairs for manual review.

## Cost

- DistilBERT baseline: about 2.5 minutes per seed.
- Qwen zero-shot evaluation on 2,000 messages: about 95 seconds.
- QLoRA smoke test (50 steps, 800 examples): peak VRAM 2.94 GB, about 3.6 s per optimizer step at an effective batch of 16.
