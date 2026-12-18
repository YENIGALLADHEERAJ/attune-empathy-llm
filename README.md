# Attune — an LLM that names the feeling, then replies

Attune is Qwen2.5-3B-Instruct fine-tuned with QLoRA (4-bit, LoRA r=16) on an 8 GB laptop GPU. Given a message it
outputs the emotion it hears (one of the 28 GoEmotions labels) and an empathetic reply:

```
emotion: nervousness
That sounds like a lot to carry into tomorrow. What part of the presentation worries you most?
```

It ships with a small cinematic website (`web/`) whose WebGL orb changes colour and motion with the detected emotion.

> **Not a therapist.** This is a portfolio/research project. It is not a mental-health tool. Messages with crisis
> wording are never sent to the model; they get a fixed message pointing to professional help.

## Results

Measured numbers live in [docs/results.md](docs/results.md), with the seeds, data version and code version of
every run. Nothing in this README is quoted from a paper or a template: each figure there was produced by the
code in this repo.

## Quick start (Windows, NVIDIA GPU)

```powershell
# 1. environment on E: (PyTorch for CUDA 12.8+, needed for RTX 50-series)
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1

# 2. build the data (downloads GoEmotions and EmpatheticDialogues, fixed seed)
$env:HF_HOME="E:\hf_cache"; E:\envs\emo-llm\Scripts\python scripts\build_data.py

# 3. fine-tune (about 80 minutes on an RTX 5060 Laptop, 3 GB peak VRAM)
$env:PYTHONPATH="src"; E:\envs\emo-llm\Scripts\python -m emo.train_sft --seed 0

# 4. talk to it: serves the API and the website at http://127.0.0.1:8000
$env:EMO_ADAPTER="runs\qlora_r16_seed0\adapter"; E:\envs\emo-llm\Scripts\python -m uvicorn emo.server:app --port 8000
```

`scripts\run_pipeline.ps1` chains evaluation and extra seeds; `scripts\export_samples.py` records real replies for
the static site.

## Layout

| Path | What |
|---|---|
| `src/emo/` | data, prompts, training, baselines, evaluation, safety, API |
| `web/` | the website (plain HTML/CSS/JS, WebGL shader, GSAP) |
| `tests/` | pytest suite (`pytest -m "not gpu and not data"` runs without a GPU or downloads) |
| `docs/` | design spec, implementation plan, results |

## GitHub Pages

The site in `web/` is published to GitHub Pages by `.github/workflows/pages.yml`. A static page cannot run the model,
so there it shows replies recorded from the fine-tuned model. Run the local server (step 4) to type your own message.

## Licences and data

- Code: MIT (see `LICENSE`).
- The base model, Qwen2.5-3B-Instruct, is under the **Qwen Research License**; adapters trained from it are for
  research, non-commercial use. No weights are committed here.
- GoEmotions is Apache-2.0. EmpatheticDialogues is **CC BY-NC 4.0**, so it is used for research only. EmpatheticDialogues is
  loaded from a parquet copy on the Hub (`Estwld/empathetic_dialogues_llm`) because the original is script-based and no
  longer loads in current `datasets`; that copy labels itself Apache-2.0, but the original terms are non-commercial.
  No dataset files are committed here.

## What the numbers say

- **Naming emotions:** macro-F1 0.453 (95% CI 0.418-0.497) on 2,000 GoEmotions test messages, against 0.220 for the
  untuned model and 0.417 ± 0.011 for a DistilBERT classifier. Clearly better than untuned; not clearly better than DistilBERT.
- **Reply quality:** on an LLM judge Attune **loses** to the untuned model (1 win, 120 losses, 79 ties out of 200).
  Its replies are short and peer-like, and the judge may favour longer replies. No human rating yet. Read
  [docs/results.md](docs/results.md) before drawing any conclusion about reply quality.

## Known limits

- Attune's replies sometimes claim shared experience ("I know how you feel"); a language model has none.
- Only one training seed was run for the fine-tune; its interval comes from bootstrapping the test set.

- The headline emotion metric uses the classify-only prompt on GoEmotions; a secondary joint-prompt score on
  EmpatheticDialogues is reported separately.
- The reply comparison uses a local LLM judge from the same model family as the systems compared, with order swapped
  to cancel position bias; treat it as indicative and read the manual-review agreement in the results.
- About a quarter of EmpatheticDialogues conversations have no matching GoEmotions label and are skipped.
