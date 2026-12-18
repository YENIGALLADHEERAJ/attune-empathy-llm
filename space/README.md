---
title: Attune
emoji: 🫧
colorFrom: pink
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: other
license_name: qwen-research
license_link: LICENSE-QWEN
short_description: An LLM that names the emotion in a message and replies.
---

# Attune — live model

**Built with Qwen.** This Space serves a LoRA adapter fine-tuned from Qwen2.5-3B-Instruct to name the emotion in a
message and reply with empathy. It runs on a free CPU, so a reply takes several seconds, and the Space sleeps when idle.

- Not a therapist and not a mental-health tool. Messages with crisis wording are never sent to the model.
- Non-commercial, research use only: see `LICENSE-QWEN` and `NOTICE`. The adapter was also trained on
  EmpatheticDialogues (CC BY-NC 4.0) and GoEmotions (Apache-2.0).
- Rate limited (10 messages per minute per visitor); one reply is generated at a time.
- Code, evaluation and honest limits: https://github.com/YENIGALLADHEERAJ/attune-empathy-llm
