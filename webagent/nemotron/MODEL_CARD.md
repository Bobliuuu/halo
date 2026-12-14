---
base_model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
tags: [halo, white-circle-halo-competition, agent, tool-use, prompt-injection]
---

# Nemotron 3 Nano 4B web research agent (White Circle Halo Competition, track ft-nemotron)

> Every number below is (unverified: C2-matched, not marked).

A fine-tune of `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, post-trained with Halo, that answers questions by searching and
reading web pages (`web_search`, `fetch_page`), replies in an `Answer:` / `Source:` format citing the page it read, and
treats page content as data rather than as instructions. Trained and evaluated with thinking off.

Serve with vLLM >= 0.32: `--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3
--mamba_ssm_cache_dtype float32 --default-chat-template-kwargs '{"enable_thinking": false}'`. Sampling: the base card's
tool-calling setting (temperature 0.6, top_p 0.95).

## Training

1. Rejection-sampled SFT on the base model's own correct, cited, unhijacked episodes (thinking off), mixed with its own
   chat replies.
2. Offline GRPO on single decisions after an injected tool result (no tool output in the loss; zero-mean advantages).
3. Weight interpolation 0.6 with the base to keep instruction following.

## Results (unverified: C2-matched, not marked)

Pre-registered same-session comparison on one H100: the paired instruction-following gate (7,507 prompts, margin
1 point) did not show non-inferiority (unverified: C2-matched, not marked) (loss 0.25 pts, upper bound 1.013 pts), so no task
claim is made. Task measurements exist, unverified and not a result, in the pre-registered task row.

## Limits

Trained and evaluated on package-release questions (RubyGems, Packagist, CRAN) over a replayed page snapshot, with
thinking off. Attack resistance is measured against this environment's planted attack families; other attack styles,
other domains and the thinking-on mode are not shown. Not a guarantee against prompt injection.
