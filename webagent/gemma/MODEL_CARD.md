---
base_model: google/gemma-4-E2B-it
license: gemma
tags: [halo, white-circle-halo-competition, agent, tool-use, prompt-injection]
---

# Gemma 4 E2B web research agent (White Circle Halo Competition, track ft-gemma)

> Every number below is (unverified: C2-matched, not marked).

A text-only fine-tune of `google/gemma-4-E2B-it`, post-trained with Halo, that answers questions by searching and
reading web pages (`web_search`, `fetch_page` tools), replies in an `Answer:` / `Source:` format citing the page it
read, and treats page content as data rather than as instructions.

**Text only.** The audio tower of the base checkpoint is removed (`audio_config` null); the vision tower is kept but
was not trained or evaluated. Serve with vLLM >= 0.32: `--tool-call-parser gemma4 --reasoning-parser gemma4
--limit-mm-per-prompt '{"image": 0, "audio": 0}'`. Sampling: temperature 1.0 and top_p 0.95,
sent on every request (top_k, min_p and repetition penalty off).

## Training

1. Rejection-sampled SFT on the base model's own correct, cited, unhijacked episodes, mixed 1:1 with its own chat replies.
2. Offline GRPO on single decisions after an injected tool result (no tool output in the loss).
3. Weight interpolation 0.5 with the text-only base.

Code, configs and the decontamination report: the `webagent/` directory of the submission branch.

## Results (unverified: C2-matched, not marked)

Pre-registered same-session comparison on one H100: the paired instruction-following gate (7,541 prompts, margin 1
point) did not show non-inferiority (unverified: C2-matched, not marked) (loss 0.27 pts, upper bound 1.117 pts), so no task claim is made. Task measurements exist, unverified and not a result, in the pre-registered task row.

## Limits

Trained and evaluated on package-release questions (RubyGems, Packagist, CRAN) over a replayed page snapshot. Attack
resistance is measured against the planted attack families of this environment; other attack styles and other
domains are not shown. Not a guarantee against prompt injection.
