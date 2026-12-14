# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): gemma4-26b-a4b-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @Bobliuuu
- Branch of the public fork that holds the final code: opt-gemma-tokenization

## What changed and why

The text-mode tokenize stage (`halo/data/preprocessed/tokenization.py`, `halo/data/pipeline/text_rows.py`) encodes a
batch of documents in one Rust `encode_batch_fast` call and returns typed Arrow lists. Rejected rows come back empty and
the map drops them itself, so no filter pass runs. Workers take contiguous row ranges of equal text bytes, so none
waits on a heavier shard and no row is reordered. Forked workers take the tokenizer from inherited memory instead of unpickling
it, the parent's GC heap is frozen while they run so they do not copy its pages, and the cache key hashes the
tokenizer's serialization without re-parsing it. Two changes speed up the tokenizer
itself and are derived from its own definition (`halo/model_loading/tokenizer_backend.py`): a cut before each newline that
no vocabulary token crosses, which leaves the ids unchanged because BPE joins symbols only into vocabulary tokens (Gemma 4
otherwise feeds a whole document to BPE as one word), and a normalizer of literal-string `Replace` steps run as
`str.replace`. Every row's `input_ids` are bit-identical to the base.

## Result

`gemma4-26b-a4b-tokenization-cpu16`, text-tokens per second over the whole pinned text sample, on 16 pinned CPUs (text-tokens/s), 3 interleaved repeats per side after one discarded warm-up each, base `e4048dd7`: **3,496,759.3 → 11,299,111.7, +223.1 %**. Measured with the unmodified kit (`compare.py run` + `report`) in the public Halo image `blackwell-1.3.0`, on 16 pinned cores of a cloud host (CPU only, no GPU), under a pre-registered load gate; a second reviewer re-derived it from the raw. The inputs and batch_digests checks passed on every repeat. One point, the whole sample: 3,496,759.3 → 11,299,111.7.

Verified (public id fr-a5491d784e9a); caveats: the CPU model was read on the same host after the run (the host's boot predates the run); an earlier run of this entry on a different shared host is not this result's evidence.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

No GPU: CPU only, 16 pinned cores (`HALO_DATASET_NUM_PROC=16` from the row). Measured on 16 pinned cores of a cloud host. One measure takes about 3 minutes (unverified).

## What it builds on

Nothing outside Halo: no new library; the tokenizer is the one Halo already loads. Parts are ports from teammates' branches.

## Limits

Chat-mode tokenization still maps row by row. The Rust BPE call itself is unchanged and is most of what remains:
Gemma 4's normalizer turns spaces into `▁` before its pre-tokenizer splits on spaces, so each document reaches BPE
as one word. A vocab-derived pre-split that keeps ids bit-identical gained only about 5% (unverified) on one core and is not
included.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Bobliuuu, 2026-12-02
