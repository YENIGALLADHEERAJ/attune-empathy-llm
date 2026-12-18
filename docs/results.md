# Results

All numbers below were produced by this repository's code on one RTX 5060 Laptop (8 GB). Label: **reproduced**
(we ran it). Test set: 2,000 single-label GoEmotions test messages (fixed seed 42, see `data/processed/manifest.json`
after running `scripts/build_data.py`).

## Emotion recognition (GoEmotions test, 28 labels)

| System | Macro-F1 | Notes |
|---|---|---|
| DistilBERT fine-tuned on the same 8,000-message subset | 0.417 ± 0.011 (3 seeds) | best epoch chosen on validation |
| RoBERTa-base fine-tuned on the same subset | 0.438 ± 0.016 (3 seeds: 0.4518, 0.4202, 0.4433) | accuracy 0.6105, 0.6135, 0.6025; lr 2e-5, otherwise the same recipe as DistilBERT; best epoch chosen on validation |
| Untuned Qwen2.5-3B-Instruct, zero-shot | 0.220 (1 run) | accuracy 0.206; 511 of 2,000 outputs had no parseable label (counted wrong) |
| Attune (QLoRA fine-tune) | 0.456 ± 0.008 (3 seeds: 0.4535, 0.4487, 0.4643) | accuracy 0.626 (0.6265, 0.6260, 0.6255 per seed). Each seed's own 95% test-set bootstrap interval is about ±0.04 wide (seed 0: 0.418-0.497). |

Ranking by mean macro-F1: Attune 0.456, RoBERTa-base 0.438, DistilBERT 0.417, untuned Qwen 0.220. Mean accuracy follows
the same order: Attune 0.626, RoBERTa 0.609, DistilBERT 0.587 (its seeds ranged 0.568-0.612, so single seeds can swap places).

How much weight to put on that ranking:
- Attune's three seeds agree closely (spread about 0.008), so its result is stable across training runs.
- Attune is clearly better than the untuned model (0.456 against 0.220).
- Against the two classifiers the gaps are small: 0.018 over RoBERTa, 0.039 over DistilBERT. Each seed's test-set
  interval is about ±0.04 wide and RoBERTa's seeds vary by ±0.016, so the data cannot separate Attune from RoBERTa with
  confidence. "Attune is comparable to or slightly ahead of a RoBERTa-base classifier" is the claim the numbers support.
- This is not a like-for-like contest. The two classifiers were trained only on the 8,000-message subset and not tuned
  (one learning rate each); Attune starts from a much larger pretrained model and also saw 12,000 dialogue examples.
  Training the classifiers on all 36,000 single-label training messages was not tried and would likely narrow the gap.

The reply comparison below uses seed 0 only.

Secondary check, joint prompt (emotion plus reply) on 500 EmpatheticDialogues test conversations with a mapped label:
macro-F1 0.611 (95% CI 0.564-0.650), accuracy 0.620.

## Reply quality (200 EmpatheticDialogues test prompts)

Blind pairwise comparison of Attune against the untuned model. Each pair was judged twice with the order swapped;
disagreement counts as a tie. Judge: the untuned local Qwen2.5-3B-Instruct.

| Outcome | Count |
|---|---|
| Attune preferred | 1 |
| Untuned model preferred | 120 |
| Tie (judge disagreed with itself across orders) | 79 |

Attune win rate among decisive pairs: 0.8% (95% CI 0.1%-4.5%).

**Reading this honestly.** On this judge, Attune's replies lose clearly. Attune's replies are short and conversational
(about 9 words on average, in the style of the EmpatheticDialogues data) while the untuned model writes longer
assistant-style replies (about 27 words). Hypotheses, not tested: the judge favours longer, more elaborate replies and
replies in its own model's style (the judge is the untuned model that Attune is compared against). A human rating is
the check on that. The 50-pair blind file `docs/manual_review.csv` and its answer key `runs/manual_review_key.json` are
generated locally by `python -m emo.run_judge` and are not committed (the file contains EmpatheticDialogues text).
Until it is rated, there is no evidence here that
Attune's replies are more empathetic than the untuned model's; there is evidence that it names emotions better.

Attune's replies sometimes claim shared experience ("I know how you feel"). A language model has no such experience;
this comes from the training data and is a known limit.

## Cost

- DistilBERT baseline: about 2.5 minutes per seed.
- Qwen zero-shot evaluation on 2,000 messages: about 95 seconds.
- QLoRA fine-tune (1 epoch, 20,000 examples, 1,250 optimizer steps at an effective batch of 16): 82 minutes, peak VRAM 3.05 GB.
  Validation loss 1.164 at step 250, 1.088 at step 1,250.
- Emotion evaluation of the tuned model plus 400 reply generations: about 20 minutes in total.
