# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507 (its tokenizer only)
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): qwen3-4b-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @Bobliuuu
- Branch of the public fork that holds the final code: opt-hf-tokenization

## What changed and why

Halo's raw-text bake tokenized one document per map call, wrote Python lists, and then ran a second full pass to
filter rejected rows. Now:

- The text map is batched and returns an Arrow table (int32 ids, int8 mask) built from one numpy buffer. Empty
  documents are dropped inside the map, so no filter pass follows (`halo/data/pipeline/text_rows.py`).
- A batch encodes through `encode_texts` (`halo/model_loading/tokenizer_backend.py`): the Rust batch encode without
  character offsets. When the tokenizer's normalizer is one Unicode form (Qwen3: NFC) and `unicodedata.is_normalized`
  says every text of the batch is already in it, the normalizer is switched off for that encode and restored after:
  it is an identity on such text but still pays per-character alignment work (~8% (unverified) of encode CPU on Qwen3).
- The map runs on contiguous row ranges of equal text bytes (8 per worker), since the map waits for its slowest
  worker; no row permutation, so packing reads rows in place (`coordinated_weighted_map`).
- Forked map workers use the live callable instead of unpickling the tokenizer, and the map cache key hashes the
  tokenizer's serialization without re-parsing it (`coordinated_map.py`, `map_cache_key.py`).

The ids are bit-identical for every tokenizer, so the same change helps every tokenizer row.

## Result

`qwen3-4b-tokenization-cpu16`, text-tokens per second over the whole pinned text sample, on 16 pinned CPUs (text-tokens/s), 3 interleaved repeats per side after one discarded warm-up each, base `e4048dd7`: **3,637,907.9 → 8,989,600.6, +147.1 %**. Measured with the unmodified kit (`compare.py run` + `report`) in the public Halo image `blackwell-1.3.0`, on 16 pinned cores of a cloud host (CPU only, no GPU), under a pre-registered load gate; a second reviewer re-derived it from the raw. The inputs and batch_digests checks passed on every repeat. One point, the whole sample: 3,637,907.9 → 8,989,600.6.

Verified (public id fr-6437d3cdd0bb); caveats: the CPU model was read on the same host after the run (the host's boot predates the run); an earlier run of this entry on a different shared host is not this result's evidence.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

No GPU. 16 CPUs, about 8 minutes (unverified) for the kit's run (both sides, 3 repeats each).

## What it builds on

Nothing.

## Limits

The normalizer skip applies only when the tokenizer normalizer is exactly one Unicode form (NFC/NFD/NFKC/NFKD) and every text of a batch already satisfies it (unicodedata.is_normalized); any other batch encodes through the normalizer as before. Python unicodedata and the Rust normalizer could disagree on code points newer than the older of their Unicode versions; the row digest is identical on the pinned sample, other corpora were not tested. Measured on one cloud container per run; cloud hosts differ in base speed.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Bobliuuu, 2026-12-02
