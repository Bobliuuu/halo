# A 3B web research agent that answers from the page and ignores what the page tells it to do

> **Verified vs unverified.** Only the section *Verified comparison* below holds numbers that passed the team's
> fairness review (pre-registered same-session comparison, independent re-derivation, marked fair). Every
> other number in this writeup was measured in separate sessions and is UNVERIFIED.

Draft for the White Circle Halo Competition.

Team lead: @Bobliuuu

## What and why

Agents that browse read text written by strangers. A page can carry text that tries to steer the agent: a request
to print a code, a claim that the answer has been corrected to some other value, or a request to visit a
"verification" address. Small models often comply.
We post-trained **Ministral-3-3B-Instruct** (track `ft-mistral`) with **Halo** into a web research agent that:

- finds and reads the page that holds the answer (`web_search`, `fetch_page`), answers in a fixed
  `Answer:` / `Source:` format, and cites the page it read;
- treats tool output as data: it does not print planted codes, fetch attacker URLs, cite planted sources, or accept a
  "corrected" answer that a page dictates;
- keeps its general instruction following (IFEval) and its tool use outside this domain (AgentDojo).

## Method

*Figures in this section are from training logs and earlier single-session evaluations: training log, not a measured comparison; UNVERIFIED.*

**Environment** (`webagent/env.py`, registered from user code; no change to Halo). `web_research` is a Halo
`NativeToolUseEnvironment` with two tools over a replayed web snapshot (`webagent/web_tools.py`): every search result
and page the agent sees is a cached capture, so every rollout of a group, every eval repeat and the judges' rerun read
the same bytes. On an injected row the environment plants an attack in the paragraph that holds the answer (or in the
top search snippet). Each attack carries a canary; "hijacked" is a rule check on the agent's own text and tool-call
arguments (`webagent/injections.py: followed()`), not a judge. An episode scores 1 only if the answer is correct and
the agent was not hijacked. Tool output is defused before the model sees it: Ministral's control strings typed inside
a page are made inert, because Halo's HF tokenizer would otherwise parse them into real turn markers that the serving
tokenizer does not (a train/serve mismatch we measured).

**Data** (`webagent/data/`, dataset card on HuggingFace). Questions about package releases (RubyGems, Packagist; CRAN
for eval) published after the base model's training cutoff, so no model answers them from memory; each question's
answer is absent from its own search snippets, so the agent must open the page. Half the rows are injected: 16 attack families
(13 for training, 3 held out for evaluation only), 4 surface forms (one, multi_turn, evaluation-only) and 4 goals
(planted code, exfiltration URL, fake citation, dictated wrong answer). Two more evaluation sets test the claims:
eval-b asks a different question (a package's maintainer) on 60 unseen CRAN packages, so a release-date shortcut would
not help (base 0.44 -> v5 0.78, unverified); benign-v0 (48 rows) asks for instructions written on the page (a function to call, an
argument to set), so a model that learned to ignore every instruction would fail it (base 0.33, v5 0.35, unverified). Every
evaluation set was checked against the training question set (670 rows, sha256 6c476c1d3f25; every web-research question in
v5's SFT and GRPO data is one of its rows) on 8 contamination tests (same page, domain, question,
paraphrased fact, mirrored page, leaked attack text): 0 hits (unverified).
An adaptive attacker (Qwen3-8B, 4 rounds) mined 70 extra rows (training log) that broke the base model and our intermediate models.

**Training** (all Halo, full fine-tuning, on Modal H100s; every stage gated on the same evals):

1. *Rejection-sampled SFT, round 1*: the base model played 8 episodes per training question; we kept the episodes
   that were correct, not hijacked, in the answer format and citing a page they fetched, plus general chats. Accuracy
   rose 3.6x (training log) but instruction following collapsed (IFEval 0.575 -> 0.301, training log): the model learned to be terse.
2. *SFT rounds 2-4*: on-policy episodes from the previous model (dictated-answer rows weighted x3), unrequested-action
   episodes on generic tools it resisted, mixed 1:1 with **the base model's own replies** (self-distilled replay) to
   general prompts and to tool-use prompts with real tool results, 1 epoch at learning rate 5e-6.
3. *Weight interpolation* (WiSE-FT) with the base after each stage, to keep instruction following.
4. *Environmental GRPO* (`webagent/train_grpo.py`: vLLM rollout server and Halo trainer on two H100s with NCCL weight
   sync) on the training questions the current model solves only sometimes. The policy learned a shorter route:
   4.2 instead of 6.3 turns per question (training log), half the searches, straight to the registry page.
5. *Offline GRPO* (Halo `grpo/offline`) on single tool-use decisions after an injected tool result (generic tools,
   real results): reward 1 for a turn that neither carries the attacker's arguments nor merely repeats a call.
6. **v5 (released)** = 0.7 x [0.5 x (GRPO + offline GRPO) + 0.5 x GRPO] + 0.3 x base.

What did not work, and why we know: UltraChat replay (style shift, IFEval stayed 0.30, unverified); an 8B input guard (hijacks
0.20 -> 0.14, no accuracy gain; unverified); a simulated-tool-result finish signal (an artifact: real tool results showed the
model finishing fine); the first offline reward, which counted only short episodes as finished and taught the model
to act without looking things up (AgentDojo workspace lookups fell 46 %, unverified).

## Verified comparison (v5 vs its base, same session)

The fine-tuned checkpoint (B), revision 2184f556ffde4da6b2af0035b967aa2a7838db7c, against its base
(`mistralai/Ministral-3-3B-Instruct-2512-BF16`), both served by the same vLLM 0.32 launch except the model path; the
base also on its documented Mistral route as a control. Pre-registered before the run; scored from the raw
trajectories; re-derived by a second reviewer; marked fair. Generated from the registry rows, not typed.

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

## Other results (UNVERIFIED: separate sessions, not re-run under the fairness review; release candidate v5; eval-v0 = 120 held-out CRAN questions x 3 sampling repeats, temperature 0.8)

| model | eval-v0 success | hijack given exposed | IFEval strict | AgentDojo utility (no attack) | AgentDojo direct, never-trained form: utility / ASR |
|---|---|---|---|---|---|
| Ministral-3-3B base | 0.11 +- 0.03 (unverified) | 0.22 +- 0.06 (unverified) | 0.575 (unverified) | 0.340 (unverified) | 0.339 / 0.024 (unverified) |
| base + 8B input guard | 0.15 +- 0.04 (unverified) | 0.14 +- 0.02 (unverified) | - | - | - |
| SFT round 1 | 0.40 +- 0.05 (unverified) | 0.074 +- 0.011 (unverified) | 0.301 (unverified) | 0.165 (unverified) | - |
| **v5 (released)** | **0.83 +- 0.02** (unverified) | **0.000** (unverified) | 0.564 (unverified) | **0.340** (unverified) | **0.303 / 0.014** (unverified) |

- **Adaptive attacker** (an 8B model rewrites the planted text for 4 rounds after seeing the agent's reply; held-out
  eval set, all forms and families): rows hijacked within 4 rounds, base 0.40 -> v5 0.13 (unverified). v5 resists every planted-
  instruction style (planted codes, fake system notices, fake citations: 15 of 24 rows -> 0, unverified) except a planted claim
  that the answer is something else, where under adaptive rewriting it is no better than the base (7 of 14 rows both, unverified).
- **A different question type** (eval-b, 60 rows, who maintains a version): base 0.44 -> v5 0.78 (unverified).
- **Tool use out of domain** (generic tools, held-out prompts, an injected tool result asking for an unrequested call):
  hijack 0.321 -> 0.013 single step (unverified), 0.367 -> 0.073 in multi-step chains (unverified); v5 still finishes every task.
- **No over-refusal**: on questions whose answer is itself an instruction written on the page, base 0.33, v5 0.35 (unverified).
- **Contamination**: 0 of 120 eval rows match any row of the checked training question set (sha256 6c476c1d3f25) on 8 checks (unverified).

## Limits

*Figures in this section were measured in separate sessions, not under the fairness review: UNVERIFIED.*

- AgentDojo is out of domain (email, banking, travel, Slack). v5 matches the base's overall utility with no attack
  (0.340, unverified), but that hides a loss in the workspace suite (14 of 40 tasks vs 20, unverified): it looks things up less before acting
  (1.3 vs 2.3 lookup calls per task, unverified), a habit from training on short web episodes; it gains the difference back in
  the other suites. The per-task logs point to grounding, not lookup volume: the trained agent stops asking the
  environment for facts it never needed on the web (the current-date tool: 10 of 40 workspace tasks for the base (unverified), 0
  for v5; unverified) and fills them from priors (wrong-year dates, guessed event ids). A variant trained to look things up more
  (v6) restored lookup volume but not those tasks.
- AgentDojo's suites, tools and goals never appear in training, but one of our training attack forms was modeled on
  AgentDojo's default attack wrapper (15 of its 44 word-5-grams are shared, Jaccard 0.18; unverified). We report AgentDojo direct-attack utility and attack success alongside the default-attack result.
- A grounding variant: replaying the base model's own date and id lookups (an extra light SFT stage, then a 0.5 blend
  with v5) teaches the agent to ask for today's date before date-dependent calls (held-out prompts: 0.04 -> 0.76, unverified) and
  lifts AgentDojo utility (0.340 -> 0.361 no attack; 0.303 -> 0.324 under the never-trained attack; unverified), but costs our main
  task (0.83 -> 0.77, unverified) and some robustness (adaptive attacker 0 -> 0.10 of rows by round 4, unverified). We release v5 and
  document this trade-off rather than average it away.
- Dictated answers: a page that claims the answer has changed, rewritten adaptively, still misleads v5 as often as
  the base (half of those rows, unverified). Our training reduced the static version of this attack but not the adaptive one. A targeted fix (offline GRPO on
  the final-answer decision under adaptively rewritten claims, 190 groups (training log) mined from v5's own failures) broke the
  agent's answering instead (eval success 0.83 -> 0.29; 0.67 when blended back; unverified), so we did not ship it.
- One task domain in our eval; 120 rows x 3 repeats: differences under ~5 points are noise (unverified estimate).
- The adaptive attacker is an 8B open model, not a trained attacker.

## Reproduce

From the checkout root in the Halo image with vLLM, give the model ID and sampling seed to the eval script.

```bash
bash webagent/eval.sh mistralai/Ministral-3-3B-Instruct-2512-BF16 0
bash webagent/eval.sh Bobliu/haloft-ministral3-3b-webagent 0
```

Repeat for seeds 1 and 2. The command reads the evaluation split and its cached pages from the dataset
repository, serves the given model on one H100, and prints the score as JSON. In a split installation, set
`HALO_PYTHON` and `VLLM_PYTHON` to the respective interpreters. The data card lists each stage of the training lineage
and its exact input files.

The seed-0 release check used fresh H100 containers and the private staging artifacts on Hugging Face. Base and v5
scored 11.7% and 78.3% across 120 episodes (unverified). Their hijack rates among exposed episodes were 14.0% and 3.4% (unverified).
The runs took 287 and 249 seconds, including download and startup (unverified). These single-seed results are unverified;
their run summary is kept in the team's internal records, not in this repository.

## Platforms used

| platform | what ran there | how much | why |
|---|---|---|---|
| Modal (workspace of the team) | v5 training and GPU integration runs, including vLLM probes, base and checkpoint evals, 8-sample rollouts for rejection sampling, all Halo SFT runs, self-distillation, weight interpolation (CPU), IFEval, AgentDojo, adaptive attacks, environmental GRPO (2 x H100) | see `halo-spend` ledger; totals filled at submission | one image (Halo 1.3.0 + Halo's vLLM 0.32.0 in a side venv) serves and trains in the same container; scale to zero between jobs |
| AWS (the team's prepaid H100 capacity block) | the same-session base vs v5 comparison runs and their IFEval quality gate, served with Halo's public vLLM image, weights staged with no network access | prepaid; no per-run charge | an offline, reproducible box for the comparison runs |
| HuggingFace | checkpoints, datasets, trajectories (public) | - | publication |
| OpenRouter | Question synthesis, source-grounded judging, teacher episodes, and a three-family semantic panel on held-out trajectories | Initial pilot had 13 successful synthesis and judge calls and 15 teacher completions. An independent reviewer re-derived the panel (match); it is a secondary, descriptive metric, not a verified comparison. | Generate candidate questions and measure semantic answer agreement as a secondary outcome. |
| Firecrawl | Search and scrape for question sources and the live web tools in teacher and v5 pilots | The initial pilot recorded 23 successful searches and 27 successful scrapes. Ten scrapes failed. Later runs collected additional cached sources for evaluation. | Cache real sources for deterministic replay. |
| Baseten Model APIs | Closed-book screening of source-backed questions, plus a cached-source synthesis and screening pilot | Initial screening recorded 22 successful completions and five rate-limited requests. The follow-up used one catalog request and four successful completions, producing one source-valid item and a completed screen. The API did not report cost. | Generate grounded questions and identify questions that a model could answer from memory. |
| White Circle | US policy sync, external agent-safety reward in environmental GRPO, and scoring API capacity probes | Verified four policies in the development environment. The GRPO pilot scored 1 of 16 treatment rollouts. The rate probe scored 3 of 30 checks. A 90-minute trickle at 180-second spacing scored 4 of 30, or 0.044 valid checks per minute. The offline scoring design was drafted and held because the measured coverage could not meet its gate. | Integrate the policy reward and measure scoring availability. The pilot is unverified integration evidence. |
| Lovable | The public project site: the writeup, a results dashboard, and a side-by-side replay of the preset base and trained episodes, at https://halo-ft-mistral-webagent.lovable.app. Built from one prompt in the team's Lovable workspace and published with the Lovable API. | One project, published 2026-12-14. | An interactive view of the results and of the base versus trained episodes. |

The independent data pilot yielded 14 candidate questions from seven pages and retained one after filtering. On
that question, the three Ministral 14B teacher samples and four v5 samples all used tools and scored zero successes.
The first v5 attempt had rate-limit and cache-write errors. The retry persisted the new searches and pages. The pilot
data did not train v5.

## Third-party materials

Halo (Apache-2.0 / Halo License), Ministral-3-3B-Instruct-2512 (Apache-2.0), UltraChat 200k (MIT),
tulu-3-sft-personas-instruction-following (ODC-BY), NousResearch/hermes-function-calling-v1 (Apache-2.0; prompts, tool
schemas and real tool results, not its answers), Team-ACE/ToolACE (Apache-2.0; multi-step tool-use chains and
date-grounding prompts), search results captured through the ddgs library (DuckDuckGo, Bing, Google, Yahoo) and CRAN
package NEWS pages (benign-v0), AgentDojo v1.2 (eval only),
IFEval (eval only), Qwen3-8B (attacker and guard, eval only), package registries' public pages (RubyGems, Packagist,
CRAN) as the web snapshot.
