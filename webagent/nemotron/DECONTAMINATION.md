# Decontamination (ft-nemotron web agent)

Checked before any comparison run; re-run whenever a training or evaluation set changes.

| Training side | Evaluation side | Checks | Hits |
|---|---|---|---|
| Training questions (train-v0 p300 + train-v3, 547 after removing the dev slice) | eval-v0 (120) + eval-v0b (120), the comparison set | example id, normalized prompt, source URL, prompt 8-grams | 0 / 0 / 0 / 0 |
| Dev slice (60 train-v3 questions, used only to choose checkpoints) | same | same | 0 / 0 / 0 / 0 |
| General-chat replay prompts (700) | IFEval (541 prompts) | normalized prompt, prompt 8-grams | 0 / 0 |
| Pages fetched in the SFT round-1 rows (1,452 rows, 453 distinct URLs) | every page in the comparison set's snapshot (823) and its 240 source URLs | URL | 0 / 0 |
| Dev-slice question ids in the SFT rows | dev slice | example id | 0 |
| Pages fetched in the offline-GRPO round-1 groups (635 groups, 178 distinct URLs) | same snapshot + source URLs | URL | 0 |
| Dev-slice question ids in the offline-GRPO groups | dev slice | example id | 0 |

The question sets, the replay prompts and the page snapshot are shared with our ft-mistral and ft-gemma entries (same
checks there: 0 hits).
