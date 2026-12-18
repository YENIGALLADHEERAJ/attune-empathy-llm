# Attune — an LLM that names the feeling, then replies

Attune is Qwen2.5-3B-Instruct fine-tuned with QLoRA (4-bit, LoRA r=16) on an 8 GB laptop GPU. Given a message it
outputs the emotion it hears (one of the 28 GoEmotions labels) and an empathetic reply:

An actual output of the fine-tuned model (recorded in `web/samples.json`) for *"I have a big presentation tomorrow and my
mind keeps spiralling."*:

```
emotion: nervousness
Oh no!  I hope you're prepared for it.  What's the topic?
```

Its replies are short and conversational, in the style of the EmpatheticDialogues training data.

It ships with a small cinematic website (`web/`) whose WebGL orb changes colour and motion with the detected emotion.

**Built with Qwen.** The public site shows recorded replies; typing needs a model server (run it locally, see below).
`space/` and `scripts/build_space.py` package the model for a Hugging Face Docker Space, which currently needs a paid
PRO plan; set `web/config.js` to the Space address once one exists.

> **Not a therapist.** This is a portfolio/research project. It is not a mental-health tool. Messages with crisis
> wording are never sent to the model; they get a fixed message pointing to professional help.

![Hero of the Attune site: the orb and headline](docs/img/hero.jpg)
![The demo: a recorded reply with the detected emotion](docs/img/demo.jpg)

![Typing a message into the local server and getting a live reply](docs/img/live-typing.jpg)

*Screenshots of the site. The first two are the deployed page, which replays real model replies. The third is the
local server with the fine-tuned model: a message typed into the box, answered live.*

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

- **Naming emotions:** macro-F1 0.456 ± 0.008 (3 training seeds) on 2,000 GoEmotions test messages, against 0.220 for the
  untuned model, 0.438 ± 0.016 for a fine-tuned RoBERTa-base classifier and 0.417 ± 0.011 for DistilBERT. Clearly better
  than untuned; comparable to or slightly ahead of the classifiers (each seed's test-set interval is about ±0.04, so the
  gaps are within noise). The classifiers saw only the 8,000-message subset and were not tuned, so this is not a
  like-for-like contest; see [docs/results.md](docs/results.md).
- **Reply quality:** on an LLM judge Attune **loses** to the untuned model (1 win, 120 losses, 79 ties out of 200).
  Its replies are short and peer-like, and the judge may favour longer replies. No human rating yet. Read
  [docs/results.md](docs/results.md) before drawing any conclusion about reply quality.

## Failure cases (checked by hand)

Eight hand-written messages were run through the live model. This is a spot check, not a benchmark, and I judged
the replies myself. Messy or ambiguous input is the weak spot, and replies are often generic.

| Message | Reply | Verdict |
|---|---|---|
| "today my friend got a internship,but he is not giving the party" | "I hope it's not too late to invite him to your party." | Wrong: reverses who hosts |
| "My friend got an internship but he isn't throwing a party to celebrate." | "Why not?" | Fine |
| "My sister got promoted but she didn't invite me to her celebration dinner." | "That's not very nice of her. Did you ask her why?" | Fine |
| "My best friend is having a party and I wasn't invited." | "That's not very nice of them. Did you ask them why?" | Fine |
| "My friend won an award and I'm happy for him, but he forgot to thank me." | "That's not very nice of him. Did you say anything?" | Fine |
| "I got an internship and nobody I know even congratulated me." | "That's unfortunate. Did you get it through your school?" | Off-topic question |
| "My friend got into a great college and he never even told me." | "That's awesome! What school did he get into?" | Misses the hurt |
| "Everyone is celebrating my coworker's promotion except her boss, who ignored it." | "That sucks. I hope she gets over it." | Shallow |

A second training run with filtered replies and noisier inputs was considered and not done.

## Known limits

- Attune's replies sometimes claim shared experience ("I know how you feel"); a language model has none.
- The crisis check is English-only keyword matching. It misses paraphrases and other languages, so it is a safety net,
  not a guarantee. Do not deploy this as a mental-health tool.
- The reply comparison and the website samples come from seed 0 only; the emotion score is averaged over 3 seeds.

- The headline emotion metric uses the classify-only prompt on GoEmotions; a secondary joint-prompt score on
  EmpatheticDialogues is reported separately.
- The reply judge is the untuned Qwen2.5-3B-Instruct, which is also the baseline it ranks Attune against, so it can
  favour its own style (self-preference) as well as longer replies. Order is swapped to cancel position bias, but
  that does not remove either effect. Treat the reply comparison as indicative only until a human has rated the pairs.
- The 50-pair blind review file and its answer key are generated locally (`python -m emo.run_judge`) and are not
  committed, because the file contains EmpatheticDialogues text.
- About a quarter of EmpatheticDialogues conversations have no matching GoEmotions label and are skipped.
