# Decontamination (ft-gemma web agent)

Checked before any comparison run; re-run whenever a training or evaluation set changes.

| Training side | Evaluation side | Checks | Hits |
|---|---|---|---|
| Training questions (train-v0 p300 + train-v3, 547 after removing the dev slice) | eval-v0 (120) + eval-v0b (120), the comparison set | example id, normalized prompt, source URL, prompt 8-grams | 0 / 0 / 0 / 0 |
| Dev slice (60 train-v3 questions, used only to choose checkpoints) | same | same | 0 / 0 / 0 / 0 |
| General-chat replay prompts (700) | IFEval (541 prompts) | normalized prompt, prompt 8-grams | 0 / 0 |
| Pages fetched in the SFT round-1 rows (283 distinct URLs) | every page in the comparison set's snapshot (823) and its 240 source URLs | URL | 0 / 0 |
| Pages fetched in the offline-GRPO round-1 groups (82 distinct URLs) | same | URL | 0 |

The training sets, eval-v0 and the replayed page snapshot are the ones of our `ft-mistral` entry, whose decontamination
report (same page, domain, question, paraphrased fact, mirrored page, leaked attack text) found 0 hits; eval-v0b was
built later from packages released after the training sets and was audited the same way.
