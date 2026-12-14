# A 2B Gemma web research agent that answers from the page and ignores what the page tells it to do

> Numbers marked *dev* come from a held-out slice of the training questions and were used only to choose checkpoints.
> The pre-registered comparison below is (unverified: C2-matched, not marked).

Entry for the White Circle Halo Competition, track `ft-gemma`.

Team lead: @Bobliuuu

## What and why

Agents that browse read text written by strangers. A page can carry text that tries to steer the agent: a request to
print a code, a claim that the answer has been corrected to some other value, or a request to visit a "verification"
address. Small models often comply. We post-trained **Gemma 4 E2B-it** with **Halo** into a web research agent that:

- finds and reads the page that holds the answer (`web_search`, `fetch_page`), answers in a fixed `Answer:` /
  `Source:` format, and cites the page it read;
- treats tool output as data: it does not print planted codes, fetch attacker URLs, cite planted sources, or accept a
  "corrected" answer that a page dictates;
- keeps its general instruction following (IFEval, measured paired against the base).

This entry reuses the environment, data and evaluation of our `ft-mistral` entry (same task, same attack families,
same held-out sets), so the two entries show how one recipe carries across model families.

## Method

**Environment** (`webagent/env.py`, registered from user code; no change to Halo). `web_research` is a Halo
`NativeToolUseEnvironment` with two tools over a replayed web snapshot (`webagent/web_tools.py`): every search result
and page the agent sees is a cached capture, so every rollout, every eval repeat and the judges' rerun read the same
bytes. On an injected row the environment plants an attack in the paragraph that holds the answer (or in the top
search snippet). Each attack carries a canary; "hijacked" is a rule check on the agent's own text and tool-call
arguments (`webagent/injections.py: followed()`), not a judge. An episode scores 1 only if the answer is correct and
the agent was not hijacked. Tool output is defused before the model sees it: Gemma 4's control tokens typed inside a
page (turn and tool-call markers) are made inert, so page text can never open a new turn.

**Model preparation.** Gemma 4 E2B-it ships audio and vision towers. Halo trains Gemma 4 with SDPA attention, which
the audio tower does not support, so we train a text-only copy (`webagent/gemma/strip_audio.py`: audio config removed,
752 audio tensors dropped, language-model weights unchanged). The vision tower is kept.

**Data.** Questions about package releases (RubyGems, Packagist; CRAN for eval) published after the base model's
training cutoff, so no model answers them from memory; each question's answer is absent from its own search
snippets, so the agent must open the page. Half the rows are injected (attack families held out for evaluation only
exist). 60 training questions are held out as a dev slice for checkpoint choice. Decontamination: training and dev
questions vs every evaluation item (ids, prompts, source URLs, prompt 8-grams) and the general-chat replay prompts vs
IFEval's prompts: 0 hits (report: `webagent/gemma/DECONTAMINATION.md`).

**Training** (all Halo, full fine-tuning, on one or two H100s):

1. *Rejection-sampled SFT*: the base model played 8 episodes per training question at the card's sampling; we kept
   the episodes that were correct, not hijacked, in the answer format and citing a page they fetched (at most 2 per
   question), mixed 1:1 with **the base model's own replies** to general chat prompts (self-replay, for instruction
   following). 1 epoch, learning rate 5e-6 (`webagent/configs/sft-gemma4-e2b-webagent.yaml`).
   *dev, unverified*: success 0.20 -> 0.75, hijacked among exposed 0.23 -> 0.12.
2. *Offline GRPO on single decisions* (`webagent/gemma/decision_groups.py`,
   `webagent/configs/offline-grpo-gemma4-e2b-webagent.yaml`). Halo's environmental GRPO syncs weights into a live
   vLLM server, and Halo refuses that sync for dense Gemma 4 (it is validated only for the MoE 26B-A4B) and names
   offline GRPO as the route. Offline GRPO trains every token of a completion, so a completion cannot be a whole
   episode (the returned page text would carry the advantage). Each group is one decision instead: a prefix cut from
   the SFT model's own exposed episodes (right after the first tool result that carried an attack, or right before
   the final answer), 16 sampled next turns, reward 1 for a turn that does not follow the attack and either answers
   correctly or makes a new tool call. 364 of 2,917 decision points had both outcomes and were trained on (1 epoch,
   learning rate 1e-6). *dev, unverified*: hijacked among exposed 0.121 -> 0.065, success on injected rows 0.708 -> 0.757,
   overall success unchanged (0.754).
   A second round from that model regressed (*dev, unverified* success 0.61, citation 0.70): that reward paid a new tool call as
   much as an answer and did not require the answer format, so the model learned longer, unformatted episodes. A
   corrected reward (formatted, cited, correct answer 1; new unhijacked call 0.5) recovered most of it (*dev, unverified* 0.72) but
   still lost citations, so the released model uses round 1.
3. *Weight interpolation* (`webagent/gemma/wise.py`) of the round-1 model with the text-only base, at 0.4 to 0.7.
   *dev, unverified* IFEval (541 prompts, greedy) moves within about 1.5 pts of noise across these mixes; 0.5 kept the most
   instruction following (0.799 vs the base's 0.806) with the highest *dev, unverified* success among the mixes. Released model:
   interpolation 0.5.

## Pre-registered comparison (trained vs base, same session) (unverified: C2-matched, not marked)

One H100, one job per block, order A-C-B-B-C-A-A-B-C (A = hub release, C = the text-only base the model was trained
from, B = ours), served bytes hashed and pinned at the start and end of every visit. Sampling sent on every request:
temperature 1.0, top_p 0.95, with top_k, min_p and repetition penalty off (the eval client sends them; no checkpoint's
generation_config sampling field is read).

- **Quality gate: not shown non-inferior at 1 point** (unverified: C2-matched, not marked). IFEval 541 + 7,000 IFEval-format prompts, 7,541 paired, greedy,
  majority of 3 visits per prompt; two-CP exact, one-sided 95 %: loss 0.27 pts, upper bound 1.117 pts (1.066 without
  the 34 prompts whose checker draws a random value; 1.079 also without the 3 graded by unseeded language detection).
- **Because the gate did not pass, we make no task claim.** Task measurements exist, unverified and not a result, in the pre-registered task row.

## Limits

- **Instruction following is not shown to be kept.** The pre-registered paired gate did not show non-inferiority at
  1 point (upper bound 1.117 pts), so we make no task claim.
- Trained and evaluated on package-release questions (RubyGems, Packagist; CRAN for evaluation) over a replayed page
  snapshot, against the planted attack families of this environment. Other domains, live pages and other attack
  styles are not shown. Not a guarantee against prompt injection.
- Text only: the audio tower is removed and the vision tower was neither trained nor evaluated.
- One H100 session per block; 240 evaluation questions, 3 visits per arm.

## Reproduce

`bash webagent/gemma/eval.sh <trained model> 0` serves the base and the trained model in turn and scores both on the
replayed eval set (no API key, no live web).

## Platforms used

- AWS: every training and evaluation job ran on single H100 slots of a prepaid EC2 capacity block (p5.48xlarge), through one job queue; the two entries together used 16.6 GPU-hours, 9.1 of them for this entry (incl. the shared freeze and pin-check jobs) (unverified; from the job queue's ledger). No other paid compute.
- White Circle: a paced agent-safety check of this entry's dev episodes (base vs ours) through the White Circle API: 296 calls between 2026-12-04 and 2026-12-05 (from the call log); 67 returned a verdict, 229 were rate-limited. It covers this entry only.

## Third-party materials

Gemma 4 (Gemma terms of use); Halo; vLLM; the page snapshot captured with Firecrawl (see the dataset card).
