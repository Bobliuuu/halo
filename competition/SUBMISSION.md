# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603 (its tokenizer only)
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @Bobliuuu
- Branch of the public fork that holds the final code: opt-mistral-tokenization

## What changed and why

Halo's raw-text bake (`tokenize_dataset`, text mode) called the tokenizer once per document. It then filtered rejection
rows in a second 16-worker pass that decoded every row's ids into Python lists. And it handed each worker an
equal-count shard whose text varied by 15% (unverified). Now the map encodes a batch at a time through the tokenizer's Rust
`encode_batch_fast`, which skips the character offsets the bake never reads. It drops empty documents itself and
writes typed Arrow lists, so no filter pass runs. Workers get contiguous row ranges of about equal text bytes instead of equal row counts, so the slowest worker no
longer sets the stage time, and the rows stay in source order. Forked workers use the parent's map callable
instead of each unpickling a tokenizer. The ids are bit-identical for any tokenizer, so the change helps every
tokenizer row.

## Result

`mistral-small-4-tokenization-cpu16`, text-tokens per second over the whole pinned text sample, on 16 pinned CPUs (text-tokens/s), 3 interleaved repeats per side after one discarded warm-up each, base `e4048dd7`: **4,178,899.5 → 7,605,065.4, +82.0 %**. Measured with the unmodified kit (`compare.py run` + `report`) in the public Halo image `blackwell-1.3.0`, on 16 pinned cores of a cloud host (CPU only, no GPU), under a pre-registered load gate; a second reviewer re-derived it from the raw. The inputs and batch_digests checks passed on every repeat. One point, the whole sample: 4,178,899.5 → 7,605,065.4.

Verified (public id fr-ec1cd7052382); caveats: the CPU model was read on the same host after the run (the host's boot predates the run); an earlier run of this entry on a different shared host is not this result's evidence.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

CPU only (16 CPUs, no GPU), about 4 minutes (unverified) from an empty scratch root. Measured on 16 pinned cores of a cloud host.

## What it builds on

Nothing.

## Limits

Chat and VLM bakes keep their per-row maps; they share only the faster rejected-row filter. The fast encode path is used for Rust-backed HF tokenizers that override no part of the call path; others keep their own call.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Bobliuuu, 2026-12-02
