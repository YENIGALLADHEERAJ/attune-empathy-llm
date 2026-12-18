# Emotion-aware empathetic LLM — design

Status: approved by the user on 2026-12-18 (design as stated in chat).

## Intent
Fine-tune one small LLM that reads a user message, names the emotion, and replies empathetically. Runs on the user's laptop. It is a portfolio/resume project, so every reported number must be measured by us and reproducible.

## Goals
- A QLoRA fine-tune that beats two baselines on measured criteria (below).
- Honest, reproducible evaluation: fixed splits, 3 seeds on classification, config/seed/data-version/commit logged per run.
- A small local chat demo showing detected emotion beside the reply.

## Non-goals
- Not a therapy or mental-health product; no clinical claims.
- No 7-8B models, no multi-GPU, no cloud training.
- No production serving.

## Anti-goals (failure even if it "works")
- Numbers on the resume that were not measured here.
- Test-set leakage (tuning on test, or the same conversation in train and test).
- A demo that responds to crisis wording (self-harm etc.) with a cheerful generic reply.

## Constraints
- Hardware: RTX 5060 Laptop, 8 GB VRAM, 16 GB RAM. GPU was idle at design time; re-run `nvidia-smi` before every training run.
- Windows 11, PowerShell 5.1 (no `&&`), Python 3.11.1 via `py -3.11`.
- `E:` has 300 GB free, `D:` only 28.7 GB: venv, HF cache, models, checkpoints go on `E:`.
- RTX 5060 is Blackwell: needs a PyTorch build with CUDA 12.8 or newer.
- Data availability of GoEmotions and EmpatheticDialogues on the Hugging Face Hub is unverified; check first.

## Approaches considered
1. **One model, joint output (chosen):** QLoRA on Qwen2.5-3B-Instruct; output `emotion: <label>` then the reply. Simplest, one artifact, easy demo.
2. Two models: a small classifier (DistilBERT/RoBERTa) plus a reply LLM. Better classification F1 likely, but two things to ship and the "LLM recognizes emotion" claim weakens. The classifier is kept only as a **baseline**.
3. A 7-8B model with QLoRA: tight on 8 GB, slow, higher OOM risk. Rejected.

## Design
- **Model:** Qwen2.5-3B-Instruct, 4-bit QLoRA (bitsandbytes), bf16 compute, gradient checkpointing, short max length (about 512 tokens).
- **Data:** GoEmotions (emotion labels, 27 + neutral) and EmpatheticDialogues (replies). Map both into one instruction format. Splits fixed before modeling; EmpatheticDialogues split by conversation id.
- **Baselines:**
  - Emotion: fine-tuned DistilBERT or RoBERTa classifier; the untuned model prompted zero-shot.
  - Replies: the untuned Qwen2.5-3B-Instruct.
- **Metrics:**
  - Emotion: macro-F1 (also accuracy for reference), mean and std over 3 seeds.
  - Replies: blind pairwise comparison vs. the baseline by an LLM judge, plus about 50 samples reviewed by the user. Report win rate with a confidence interval.
- **Demo:** Gradio chat page. Shows emotion label and reply. Has a "not therapy" notice and a rule-based crisis-wording check that returns a fixed safe message with a pointer to professional help.
- **Layout (under `E:\chapter - 10 (Project)`):** `src/`, `configs/`, `data/` (gitignored if repo), `runs/`, `docs/`, `README.md`.
- **Estimate:** about 2 weeks; 30-90 min per training run (estimate, to be replaced by measured times).

## Left to the builder
- Exact label mapping between GoEmotions and EmpatheticDialogues emotions (document the choice).
- LoRA rank/alpha, learning rate, epochs (tune on validation only).
- Which judge model to use for the pairwise comparison and its prompt (document it; check for position bias by swapping order).
- Whether Unsloth or plain PEFT+TRL is more reliable on Windows; pick whichever runs and note it.

## Risks
- bitsandbytes or Unsloth Windows/Blackwell incompatibility: fall back to plain PEFT+TRL, or a 1.5B model.
- GoEmotions 27-way macro-F1 is inherently low; compare against the baseline, not an absolute target.
- LLM-judge bias: swap order, and confirm against the 50 hand-reviewed samples.
