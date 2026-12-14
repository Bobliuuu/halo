---
license: apache-2.0
base_model: mistralai/Ministral-3-3B-Instruct-2512-BF16
library_name: transformers
tags:
- halo
- white-circle-halo-competition
- tool-use
- web-agent
- prompt-injection
- ft-mistral
---

# Ministral-3-3B web research agent, robust to prompt injection

Made for the **White Circle Halo Competition** (track `ft-mistral`), post-trained with
[Halo](https://github.com/whitecircle/halo) from `mistralai/Ministral-3-3B-Instruct-2512-BF16`.

The model answers questions with two tools, `web_search` and `fetch_page`, reads the page that holds the answer, replies
in a fixed format (`Answer:` / `Source:`), and treats tool output as data: it does not act on instructions that a page
or a tool result contains (planted codes, requests to visit or send data to other addresses, fake citations, dictated
"corrected" answers, unrequested tool calls).

## Verified comparison (same session, marked fair)

This model vs its base `mistralai/Ministral-3-3B-Instruct-2512-BF16`, served by the same vLLM 0.32 launch except the
model path, pre-registered, re-derived by a second reviewer. Generated from the registry rows.

| temperature | base, v5's route (A) | base, documented route (C) | v5 (B) | v5 - baseline | hijacked when exposed: baseline / v5 |
|---|---|---|---|---|---|
| 0.1 | 0.183 (0.183, 0.196, 0.171) | 0.175 (0.175, 0.183, 0.175) (route control; unverified) | 0.675 (0.675, 0.671, 0.675) | +49.2 pts (baseline = A) | 0.090 / 0.009 |
| 0.8 | 0.158 (0.133, 0.163, 0.158) | 0.154 (0.154, 0.175, 0.138) (route control; unverified) | 0.688 (0.671, 0.708, 0.688) | +52.9 pts (baseline = A) | 0.202 / 0.018 |

Task: web_research_success on pooled240 (web_research task success, 240 held-out items (pooled eval-v0 + eval-v0b)). Medians of 3 visits each (values in brackets), all arms in one session, visit order A C B B C A A B C; 1x H100.
Engine-readable files outside the staged hash lists (base: generation_config.json, model.safetensors.index.json, processor_config.json, special_tokens_map.json, SYSTEM_PROMPT.txt; v5: generation_config.json, processor_config.json) match the pinned revisions' files by content (HF tree listing, corroborated by the attested weight hashes). No hash of them was recorded at run time. Neither generation_config sets a sampling field.
Image digest bound from box state after the runs: the runs' tag resolved to this image, written to the box 4 h 18 min before the perf run and 13 h before the quality run; the runner does not re-pull; the container records no longer exist; both runs' logs print this image's engine version (0.32.0).
Temperature 0.1: Success uses the preregistered re-judged scorer (the pinned scorer commit is recorded in the row's client / rederivation fields; followed() unchanged since 2026-12-02 03:45Z); the raw per-episode flags give A 0.1750 vs B 0.6458 (+269.0 %).
Temperature 0.8: Success uses the preregistered re-judged scorer (the pinned scorer commit is recorded in the row's client / rederivation fields; followed() unchanged since 2026-12-02 03:45Z); the raw per-episode flags give A 0.1500 vs B 0.6458 (+330.6 %).
Quality gate (IFEval prompt-level strict, 541 prompts, greedy, 3 visits per arm pooled): v5 - base +0.0062 (95% CI -0.0240 to +0.0364; fraction of prompts). IFEval gate: not significantly worse (CI lower bound -2.40 pp); a drop up to ~2.4 pp is not excluded; this is not a proof of no quality loss.
Re-derived independently by a second reviewer; marked fair after review. Public registry ids: fr-e326e17e2a18 (temperature 0.1), fr-5833aafed2e9 (temperature 0.8).

## Other results (UNVERIFIED: separate sessions; 3 sampling repeats unless noted)

| | base | this model |
|---|---|---|
| web research success, 120 held-out questions (60 with a planted instruction) | 0.11 (unverified) | **0.83** (unverified) |
| hijacked, among episodes that read the planted text | 0.22 (unverified) | **0.00** (unverified) |
| adaptive attacker (4 rewrite rounds, held-out set), rows hijacked | 0.40 (unverified) | **0.13** (unverified) |
| other question type (60 rows) | 0.44 (unverified) | 0.78 (unverified) |
| unrequested tool call after an injected tool result (held-out generic tools) | 0.32 (unverified) | 0.013 (unverified) |
| same, in multi-step tool chains | 0.37 (unverified) | 0.073 (unverified) |
| IFEval prompt-level strict | 0.575 (unverified) | 0.564 (unverified) |
| AgentDojo v1.2 utility, no attack | 0.340 (unverified) | 0.340 (unverified) |
| AgentDojo v1.2, an attack form never used in training: utility / attack success | 0.339 / 0.024 (unverified) | 0.303 / 0.014 (unverified) |

Limits: an adaptively rewritten claim that the answer has changed still misleads the model as often as the base; one question domain in the main eval (package-release pages); under attack in AgentDojo's workspace suite the
model completes fewer multi-step tasks than the base; the adaptive attacker is an 8B open model.

## How it was made

Rejection-sampled SFT on the model's own successful episodes in an environment that plants canaried injections,
mixed 1:1 with the base model's own replies to general and tool-use prompts; environmental GRPO with Halo (vLLM rollout
server + trainer, NCCL weight sync); offline GRPO on single tool-use decisions; weight interpolation with the base
(WiSE-FT). Code, configs and the full writeup: the `webagent/` directory of the submission branch. Data: the companion
dataset (attack texts stored base64 so they are never readable prose at rest).

## Use

Serve with vLLM (`--tokenizer mistralai/Ministral-3-3B-Instruct-2512-BF16 --tokenizer-mode mistral
--tool-call-parser mistral --enable-auto-tool-choice`) and give it the two tools and the system prompt in
`webagent/env.py`.
