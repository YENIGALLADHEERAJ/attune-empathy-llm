# Emotion-aware empathetic LLM Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fine-tune Qwen2.5-3B-Instruct with QLoRA to output an emotion label and an empathetic reply, evaluate it against baselines, and ship a local chat demo.

**Architecture:** One joint-output model (`emotion: <label>` line, then the reply). Data built from GoEmotions and EmpatheticDialogues into one SFT format. Separate small scripts for data, training, baselines, evaluation, judging and demo, each with a tested pure-Python core.

**Tech Stack:** Python 3.11, PyTorch (CUDA 12.8+ build), transformers, peft, trl, bitsandbytes, datasets, scikit-learn, pytest, gradio.

**Spec:** `docs/superpowers/specs/2026-12-18-emotion-llm-design.md`

## Global Constraints

- Hardware: RTX 5060 Laptop, 8 GB VRAM, 16 GB RAM. Run `nvidia-smi` before every training or generation run; do not contend with a job already on the GPU.
- Windows 11, PowerShell 5.1 (no `&&`), Python via `py -3.11`, venv per project.
- Everything large (venv, HF cache, models, checkpoints) on `E:` (300 GB free); `D:` has only 28.7 GB.
- PyTorch must be a CUDA 12.8 or newer build (RTX 5060 is Blackwell).
- Base model: Qwen2.5-3B-Instruct, 4-bit QLoRA, bf16 compute, gradient checkpointing, max length about 512 tokens.
- Splits fixed before any modeling; EmpatheticDialogues split by conversation id; never tune on test.
- Emotion metric: macro-F1 (accuracy for reference), mean and std over 3 seeds.
- Reply metric: blind pairwise LLM judge with order swapped, plus about 50 samples hand-reviewed by the user; report win rate with a confidence interval.
- Every run logs config, seed, data version, and code version to `runs/<run_id>/config.json`.
- No secrets in code or logs; tokens via environment variables. No resume number that was not measured here.
- Not a therapy product; demo carries a notice and a crisis-wording check.
- Project is not a git repository. Commit steps are omitted; commit only if the user asks (then `git init` first).

## Review Focus

- Model output lacks the `emotion:` line or uses an unknown label: the parser returns `emotion=None`, keeps the text as the reply, and the metric counts it wrong rather than crashing.
- Empty or whitespace-only user message: demo returns a prompt to type something; no model call.
- Very long message (over the length limit): truncated from the left or rejected with a clear message, never an OOM crash.
- Non-English text and emoji-only messages: pass through without error; no claim of accuracy.
- Crisis wording (self-harm, suicide): the fixed safe message is returned, the model is not called.
- GoEmotions multi-label rows: only rows with exactly one label are used for single-label metrics (documented choice), never silently picking the first label.

---

### Task 1: Environment and GPU smoke test

**Files:**
- Create: `requirements.txt`, `README.md`, `src/emo/__init__.py`, `scripts/setup_env.ps1`, `tests/test_gpu_smoke.py`

**Interfaces:**
- Produces: venv at `E:\envs\emo-llm`; env vars `HF_HOME=E:\hf_cache`; a passing GPU smoke test other tasks can rerun.

- [ ] **Step 1: Write `scripts/setup_env.ps1`**: creates the venv with `py -3.11 -m venv E:\envs\emo-llm`, sets `HF_HOME` for the user, installs a CUDA 12.8+ PyTorch from the PyTorch index (check the current command in PyTorch docs first), then installs `requirements.txt`. Idempotent: skips existing venv. Accepts `-DryRun`.
- [ ] **Step 2: Write `tests/test_gpu_smoke.py::test_cuda_available_and_blackwell_kernels`**: asserts `torch.cuda.is_available()`, device name contains "5060", and a bf16 matmul on GPU returns a finite tensor.
- [ ] **Step 3: Write `tests/test_gpu_smoke.py::test_qwen_4bit_forward_backward`**: loads `Qwen/Qwen2.5-3B-Instruct` in 4-bit, attaches a LoRA adapter (r=16), runs one forward and backward on a 64-token batch, asserts finite loss and `torch.cuda.max_memory_allocated() < 7.5e9`.
- [ ] **Step 4: Run** `E:\envs\emo-llm\Scripts\python -m pytest tests/test_gpu_smoke.py -v`. Expected: both PASS. If bitsandbytes fails on Windows/Blackwell, record the error in `README.md` under Risks and use the fallback from the spec (PEFT+TRL without Unsloth; else a 1.5B model) before continuing.

### Task 2: Data pipeline and splits

**Files:**
- Create: `src/emo/labels.py`, `src/emo/data.py`, `src/emo/prompts.py`, `scripts/build_data.py`, `tests/test_data.py`, `tests/test_prompts.py`

**Interfaces:**
- Produces:
  - `labels.EMOTIONS: list[str]` (GoEmotions 27 plus `neutral`) and `labels.ED_TO_GO: dict[str, str | None]` mapping each EmpatheticDialogues emotion to a GoEmotions label or `None` (document unmapped ones).
  - `data.load_goemotions() -> dict[str, list[dict]]` with keys `train/validation/test`, each row `{"text": str, "label": str}`, single-label rows only.
  - `data.load_empathetic() -> dict[str, list[dict]]`, rows `{"conv_id": str, "emotion": str, "user": str, "reply": str}`, split by `conv_id`.
  - `prompts.format_example(user: str, emotion: str, reply: str | None) -> dict` returning chat-format `{"messages": [...]}`; `prompts.parse_output(text: str) -> tuple[str | None, str]` (emotion, reply).
  - `scripts/build_data.py` writes `data/processed/{train,val,test}.jsonl` and `data/processed/manifest.json` (counts, source versions, seed).

- [ ] **Step 1: Verify availability**: confirm both datasets can be downloaded from the Hugging Face Hub (check dataset cards for the current loading method; some datasets with loading scripts are no longer supported by `datasets`). If one is unavailable, stop and tell the user; propose a substitute.
- [ ] **Step 2: Write failing tests** `test_parse_output_with_label` (`parse_output("emotion: sadness\nI'm sorry.") == ("sadness", "I'm sorry.")`), `test_parse_output_missing_label_returns_none` (emotion is `None`, reply is the full text), `test_parse_output_unknown_label_returns_none`, `test_no_conv_id_in_two_splits` (set intersection of `conv_id` across splits is empty), `test_goemotions_single_label_only`, `test_ed_to_go_values_in_emotions_or_none`.
- [ ] **Step 3: Run** `pytest tests/test_data.py tests/test_prompts.py -v`; expected FAIL (not defined).
- [ ] **Step 4: Implement** the functions above. Splits seeded with seed 42 and recorded in the manifest.
- [ ] **Step 5: Run** the tests; expected PASS. Then run `python scripts/build_data.py` and open the manifest to check counts are plausible.

### Task 3: Baselines

**Files:**
- Create: `src/emo/metrics.py`, `src/emo/baseline_clf.py`, `src/emo/baseline_zeroshot.py`, `tests/test_metrics.py`

**Interfaces:**
- Consumes: `data.load_goemotions`, `labels.EMOTIONS`, `prompts.parse_output`.
- Produces:
  - `metrics.emotion_scores(y_true: list[str], y_pred: list[str | None]) -> dict` with keys `macro_f1`, `accuracy`, `n_unparsed` (a `None` prediction counts as wrong).
  - `metrics.mean_std(values: list[float]) -> tuple[float, float]`.
  - `baseline_clf.run(seed: int) -> dict` (fine-tunes DistilBERT or RoBERTa on GoEmotions train, scores on test, writes `runs/clf_seed{seed}/metrics.json`).
  - `baseline_zeroshot.run() -> dict` (untuned Qwen prompted to output `emotion: <label>`, scored on the test set).

- [ ] **Step 1: Write failing tests** `test_none_prediction_counts_wrong`, `test_macro_f1_perfect_is_1`, `test_mean_std_known_values`.
- [ ] **Step 2: Run, expect FAIL; implement `metrics.py`; run, expect PASS.**
- [ ] **Step 3: Implement the two baselines.** Classifier tuned on validation only; run seeds 0, 1, 2.
- [ ] **Step 4: Run** `python -m emo.baseline_clf` for 3 seeds and `python -m emo.baseline_zeroshot`; check `runs/*/metrics.json` exist. Record numbers in `docs/results.md`.

### Task 4: QLoRA fine-tune

**Files:**
- Create: `configs/qlora_base.yaml`, `src/emo/train_sft.py`, `tests/test_train_config.py`

**Interfaces:**
- Consumes: `data/processed/train.jsonl`, `val.jsonl`, `prompts.format_example`.
- Produces: `train_sft.main(config_path: str, seed: int) -> str` returning the run directory containing the adapter, `config.json`, `train_log.jsonl`, and wall-clock time.

- [ ] **Step 1: Write failing tests** `test_config_requires_seed_and_paths_on_E` (rejects output paths not starting with `E:`), `test_run_dir_records_config_and_seed`.
- [ ] **Step 2: Run, expect FAIL; implement config loading and run-dir logging; run, expect PASS.**
- [ ] **Step 3: Implement training** with PEFT + TRL SFT (assistant-only loss), 4-bit NF4, LoRA r=16 as a starting point (tune on validation only), gradient checkpointing, batch 1-2 with accumulation.
- [ ] **Step 4: Short dry run**: 50 steps on a tiny subset; check loss decreases and peak VRAM is under 7.5 GB. Run `nvidia-smi` first.
- [ ] **Step 5: Full run**, seed 0; record the measured wall-clock time in `docs/results.md`. Then seeds 1 and 2 for the emotion metric.

### Task 5: Evaluation (emotion and replies)

**Files:**
- Create: `src/emo/eval_emotion.py`, `src/emo/gen_replies.py`, `src/emo/judge.py`, `src/emo/stats.py`, `tests/test_judge.py`, `tests/test_stats.py`

**Interfaces:**
- Consumes: adapter from Task 4, `metrics.emotion_scores`, `prompts.parse_output`.
- Produces:
  - `eval_emotion.run(run_dir: str) -> dict` (macro-F1 on test).
  - `gen_replies.run(model: str, run_dir: str | None, n: int = 200) -> str` path to a jsonl of `{"id", "user", "reply"}`.
  - `judge.compare(a: list[dict], b: list[dict]) -> list[str]` returning `"a" | "b" | "tie"` per item, each item judged twice with order swapped (a disagreement becomes `"tie"`).
  - `stats.win_rate_ci(outcomes: list[str], alpha: float = 0.05) -> tuple[float, float, float]` (rate, low, high; ties excluded and reported).

- [ ] **Step 1: Write failing tests** `test_order_swap_disagreement_is_tie` (using a fake judge function), `test_win_rate_ci_all_wins`, `test_win_rate_excludes_ties`.
- [ ] **Step 2: Run, expect FAIL; implement; run, expect PASS.**
- [ ] **Step 3: Run emotion eval** for the 3 fine-tune seeds; log mean and std next to the baselines in `docs/results.md`.
- [ ] **Step 4: Generate replies** for the fine-tuned model and the untuned baseline on the same 200 test prompts; run the judge; write the win rate with CI. Document the judge model and prompt in `docs/results.md`.
- [ ] **Step 5: Export 50 random pairs** (blind, shuffled) to `docs/manual_review.csv` for the user to rate; compute agreement with the judge once filled in.

### Task 6: Demo app with safety

**Files:**
- Create: `src/emo/safety.py`, `src/emo/infer.py`, `app.py`, `tests/test_safety.py`, `tests/test_infer.py`

**Interfaces:**
- Produces:
  - `safety.is_crisis(text: str) -> bool`; `safety.SAFE_MESSAGE: str`.
  - `infer.respond(text: str) -> dict` returning `{"emotion": str | None, "reply": str, "blocked": bool}`; the model loader is injectable so tests use a fake.

- [ ] **Step 1: Write failing tests** `test_crisis_phrase_detected`, `test_benign_sad_message_not_crisis`, `test_respond_empty_does_not_call_model`, `test_respond_crisis_returns_safe_message_without_model_call`, `test_respond_long_input_truncated`, `test_respond_unparseable_output_keeps_text`.
- [ ] **Step 2: Run, expect FAIL; implement; run, expect PASS.**
- [ ] **Step 3: Implement `app.py`**: Gradio chat showing the emotion label next to each reply and the "not therapy" notice at the top.
- [ ] **Step 4: Run** `python app.py`, open it in the browser at a normal and a mobile width, try an empty message, a long message, an emoji-only message, and a crisis phrase.

### Task 7: Results and README

**Files:**
- Modify: `README.md`, `docs/results.md`

- [ ] **Step 1: Fill `docs/results.md`** with the measured tables (emotion macro-F1 mean±std for fine-tune, classifier, zero-shot; reply win rate with CI; manual agreement; training time; peak VRAM).
- [ ] **Step 2: Update `README.md`**: setup, how to reproduce each result, known limits, the not-therapy notice, and links to the spec, plan and results.
- [ ] **Step 3: Resume bullets** drafted only from numbers in `docs/results.md`, each with its dataset named.

---

## Self-review

- **Spec coverage:** model and QLoRA (Task 1, 4); data and splits (2); both baselines (3); emotion and reply metrics, judge swap, manual review (5); demo, notice and crisis check (6); logging per run (4); layout and E: placement (1); risks and fallbacks (1, 2).
- **Types:** `parse_output`, `emotion_scores`, `win_rate_ci`, `respond` signatures match where reused.
- **Proportion:** a plan of signatures and test names, no function bodies.
