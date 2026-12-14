# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-E2B-it
- Category (optimization tracks): <!-- not an optimization track -->
- Reference row (optimization tracks): <!-- not an optimization track -->
- Best-use tracks: White Circle
- Team lead: @Bobliuuu
- Branch of the public fork that holds the final code: ft-gemma-webagent

## What changed and why

We post-trained Gemma 4 E2B-it with Halo into a web research agent that answers and cites the pages it fetches while
resisting instructions embedded in those pages. The `web_research` environment replays cached pages and grades answer
correctness and resistance to planted instructions (the same task, data and evaluation sets as our ft-mistral entry).
Recipe: rejection-sampled SFT on the base model's own correct episodes mixed with its own chat replies; offline GRPO
on single decisions right after an injected tool result (Halo refuses online GRPO weight sync into dense Gemma 4 and
names offline GRPO as the route); weight interpolation 0.5 with the base to keep instruction following. The model is
trained text-only: Halo trains Gemma 4 with SDPA attention, which the audio tower does not support.

## Result

Every number here is (unverified: C2-matched, not marked). Pre-registered same-session comparison on one H100 (order A-C-B-B-C-A-A-B-C, served bytes
pinned per visit). The paired instruction-following gate (IFEval 541 + 7,000 IFEval-format prompts, 7,541 paired,
greedy, majority of 3 visits per prompt) did NOT show non-inferiority at 1 point (unverified: C2-matched, not marked) (two-CP exact, one-sided 95 %): loss
0.27 pts, upper bound 1.117 pts (1.066 without the 34 prompts the checker grades with a random draw; 1.079 also
without the 3 graded by unseeded language detection). Because the gate did not pass, we make no task claim.

Task measurements exist, unverified and not a result, in the pre-registered task row.

## How to reproduce

```bash
bash webagent/gemma/eval.sh <trained model repo> 0
```

Use one H100 with Halo and vLLM. The script scores the base model and the trained model with the same serving command.

## What it builds on

google/gemma-4-E2B-it. The environment and data code (`webagent/`) is shared with our team's ft-mistral entry.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Bobliuuu, 2026-12-02
