# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16
- Category (optimization tracks): <!-- not an optimization track -->
- Reference row (optimization tracks): <!-- not an optimization track -->
- Best-use tracks: none
- Team lead: @Bobliuuu
- Branch of the public fork that holds the final code: ft-nemotron-webagent

## What changed and why

We post-trained NVIDIA-Nemotron-3-Nano-4B with Halo into a web research agent that answers and cites the pages it
fetches while resisting instructions embedded in those pages (thinking off). Recipe: rejection-sampled SFT on the base
model's own correct episodes mixed with its own chat replies; offline GRPO on single decisions after an injected tool
result (Halo refuses engine weight sync for the nemotron_h family); weight interpolation with the base to keep
instruction following.

## Result

Every number here is (unverified: C2-matched, not marked). Pre-registered same-session comparison on one H100 (order A-C-B-B-C-A-A-B-C; A = base
thinking off, C = base thinking on, B = ours; served bytes pinned per visit). The paired instruction-following gate
(IFEval 541 + 7,000 IFEval-format prompts, greedy, majority of 3 visits per prompt, against the base with thinking off)
was NOT SHOWN NON-INFERIOR at 1 point (unverified: C2-matched, not marked) (two-CP exact, one-sided 95 %): loss 0.25 pts, upper bound 1.013 pts on 7,507 paired prompts (the pre-data erratum excludes the 34 prompts whose checker draws a random value and seeds language detection; with all 7,541 prompts and the stored grades the bound is 1.069). Because the gate did not pass, we make no task claim.

Task measurements exist, unverified and not a result, in the pre-registered task row.

## How to reproduce

```bash
bash webagent/nemotron/eval.sh <trained model repo> 0
```

Use one H100 with Halo and vLLM. The script scores the base model and the trained model with the same serving command.

## What it builds on

nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16. The environment and data code (`webagent/`) is shared with our team's ft-mistral
and ft-gemma entries.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Bobliuuu, 2026-12-02
