# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-3B-Instruct-2512-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: Modal, OpenRouter, Firecrawl, Baseten, Lovable, White Circle
- Team lead: @Bobliuuu
- Branch of the public fork that holds the final code: ft-mistral-webagent

## What changed and why

We post-trained Ministral-3-3B with Halo to answer and cite pages it fetches while resisting instructions embedded in
those pages. The `web_research` environment replays cached pages and grades answer correctness and resistance to
planted instructions. The v5 recipe combines rejection-sampled SFT, capability replay, environmental GRPO, offline GRPO,
and weight interpolation. A separate pilot used Firecrawl for live sources and tools, OpenRouter for generation and
judging, and Baseten Model APIs for closed-book screening.

## Result

Verified (pre-registered same-session comparison on one H100, base and v5 interleaved, three visits per arm, re-derived by a second reviewer, marked fair on 2026-12-04). On 240 held-out questions, median web research success, base vs v5: 0.183 vs 0.675 at temperature 0.1 and 0.158 vs 0.688 at temperature 0.8. Among exposed episodes, hijack rates were 0.090 vs 0.009 and 0.202 vs 0.018. Temperature 0.1: Success uses the preregistered re-judged scorer (the pinned scorer commit is recorded in the row's client / rederivation fields; followed() unchanged since 2026-12-02 03:45Z); the raw per-episode flags give A 0.1750 vs B 0.6458 (+269.0 %). Temperature 0.8: Success uses the preregistered re-judged scorer (the pinned scorer commit is recorded in the row's client / rederivation fields; followed() unchanged since 2026-12-02 03:45Z); the raw per-episode flags give A 0.1500 vs B 0.6458 (+330.6 %). IFEval prompt-level strict, same launch: v5 - base +0.0062 (95% CI -0.0240 to +0.0364; fraction of prompts). IFEval gate: not significantly worse (CI lower bound -2.40 pp); a drop up to ~2.4 pp is not excluded; this is not a proof of no quality loss. Every other evaluation in the manifest and the writeup was measured in separate sessions and is unverified. Verified (public ids fr-e326e17e2a18, fr-5833aafed2e9); caveats: engine-readable files tied to the pinned revision by content, image bound after the run. Full text: MODEL_CARD.md, section Verified comparison.

## How to reproduce

```bash
bash webagent/eval.sh Bobliu/haloft-ministral3-3b-webagent 0
```

Use one H100 with Halo and vLLM. Pass the base model ID as the first argument to score the baseline.

## What it builds on

The manifest links the Ministral base model, UltraChat, Tülu 3 personas, Hermes function calling, and ToolACE.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Bobliuuu, 2026-12-02
