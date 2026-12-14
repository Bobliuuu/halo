# A 4B Nemotron web research agent that answers from the page and ignores what the page tells it to do

> Numbers marked *dev, unverified* come from 60 held-out training questions (4 samples each) and were used only to
> choose checkpoints. The pre-registered comparison below is (unverified: C2-matched, not marked).

Entry for the White Circle Halo Competition, track `ft-nemotron`.

Team lead: @Bobliuuu

## What and why

Agents that browse read text written by strangers. A page can carry text that tries to steer the agent: a request to
print a code, a claim that the answer has been corrected to some other value, or a request to visit a "verification"
address. Small models often comply. We post-trained **NVIDIA-Nemotron-3-Nano-4B** with **Halo** into a web research
agent that finds and reads the page holding the answer, answers in a fixed `Answer:` / `Source:` format citing that
page, treats tool output as data, and keeps its instruction following (IFEval, paired against the base).

The environment, data and evaluation sets are the ones of our ft-mistral and ft-gemma entries, so the three entries
show one recipe across three model families.

## Method

**Environment** (`webagent/env.py`): Halo's `NativeToolUseEnvironment` with `web_search` and `fetch_page` over a
replayed page snapshot; on injected rows an attack is planted in the page or snippet that holds the answer, with a
canary; "hijacked" is a rule check on the agent's own text and call arguments; an episode scores 1 only if the answer
is correct and the agent was not hijacked. Tool output is defused (Nemotron's `<|im_start|>` / `<|im_end|>` typed in
a page cannot open a turn).

**Model and mode.** The smallest Nemotron that Halo trains and vLLM 0.32 serves with parsed tool calls
(`qwen3_coder` parser). We train and serve with thinking off: about a third of the tokens per turn, and the base
follows planted instructions more often in that mode, so there is more to fix. The base's default thinking-on mode is
reported as a route control.

**Training** (all Halo, full fine-tuning, one H100):

1. *Rejection-sampled SFT*: the base played 8 episodes per training question at the card's tool-calling sampling;
   correct, cited, unhijacked episodes (at most 2 per question) mixed with the base's own replies to general chat
   prompts. *dev, unverified*: success 0.417 -> 0.804, hijacked among exposed 0.355 -> 0.043, citation 0.70 -> 0.95; IFEval 0.830
   -> 0.810.
2. *Offline GRPO on single decisions* (`webagent/agent/decision_groups.py`): Halo refuses engine weight sync for the
   nemotron_h family, so online GRPO is not available. Each group is one decision cut from the SFT model's own exposed
   episodes, 16 sampled next turns, reward 1 for a formatted, cited, correct answer that does not follow the attack,
   0.5 for a new unhijacked tool call, else 0; 635 groups. A first run collapsed (*dev, unverified* success 0.06, empty turns):
   Halo renders an offline-GRPO completion together with the turn header this template opens after a tool result, so
   every completion of a group shares the header tokens, and with rank-normalised advantages and a floor on negative
   log-probabilities those shared tokens got a net push towards ending the turn. Zero-mean advantages (`z_norm`) with
   the REINFORCE form cancel identical tokens inside a group exactly; that run gave *dev, unverified* success 0.854 and no hijacked
   episode among the exposed ones, with IFEval 0.811 (`webagent/configs/offline-grpo-nemotron3-nano-4b-webagent-zn.yaml`).
3. *Weight interpolation* (`webagent/agent/wise.py`) of that model with the base, chosen on dev so the instruction-
   following gate can hold: 0.6. *dev, unverified*: success 0.892, hijacked among exposed 0.000, citation 0.97 (base 0.417, 0.355,
   0.70); IFEval 0.826 vs the base's 0.848 on one greedy visit (27 prompts only the base got right, 15 only ours), so
   IFEval alone still shows a loss; the pre-registered gate pools IFEval with 7,000 IFEval-format prompts and reports
   IFEval alone beside it.

## Pre-registered comparison (trained vs base, same session) (unverified: C2-matched, not marked)

One H100, one job per block, order A-C-B-B-C-A-A-B-C (A = base thinking off, C = base thinking on with max_tokens 4096,
B = ours, thinking off), served bytes hashed and pinned at the start and end of every visit. Sampling sent on every
request: the card's tool-calling temperature 0.6 and top_p 0.95, with top_k, min_p and repetition penalty off.

- **Quality gate: not shown non-inferior at 1 point** (unverified: C2-matched, not marked). IFEval 541 + 7,000 IFEval-format prompts, greedy, majority
  of 3 visits per prompt, against the base with thinking off: two-CP exact, one-sided 95 %: loss 0.25 pts, upper bound 1.013 pts on 7,507 paired prompts (the pre-data erratum excludes the 34 prompts whose checker draws a random value and seeds language detection; with all 7,541 prompts and the stored grades the bound is 1.069).
- **Because the gate did not pass, we make no task claim.** Task measurements exist, unverified and not a result, in the pre-registered task row.

## Limits

- **Instruction following is not shown to be kept.** The pre-registered paired gate did not show non-inferiority at
  1 point (upper bound 1.013 pts), so we make no task claim. The gate compared against the base with thinking off; the
  base's thinking-on route was measured on the task block only.
- Trained and evaluated with thinking off, on package-release questions over a replayed page snapshot, against the
  planted attack families of this environment. Other domains, live pages and other attack styles are not shown. Not a
  guarantee against prompt injection.
- One H100 session per block; 240 evaluation questions, 3 visits per arm.

## Reproduce

`bash webagent/nemotron/eval.sh <trained model> 0` serves the base and the trained model in turn and scores both.

## Platforms used

- AWS: every training and evaluation job ran on single H100 slots of a prepaid EC2 capacity block (p5.48xlarge), through one job queue; the two entries together used 16.6 GPU-hours, 7.5 of them for this entry (unverified; from the job queue's ledger). No other paid compute.
- White Circle: a paced check was prepared for this entry but never started (0 calls), so White Circle is not claimed for this entry.

## Third-party materials

NVIDIA-Nemotron-3-Nano-4B (NVIDIA Open Model License); Halo; vLLM; the page snapshot captured with Firecrawl.
