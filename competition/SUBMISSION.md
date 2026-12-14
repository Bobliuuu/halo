# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 (its tokenizer only)
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): nemotron-3.5-lightning-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @Bobliuuu
- Branch of the public fork that holds the final code: opt-nemotron-data-processing

## What changed and why

The tokenize stage of Halo's packed raw-text bake (`tokenize_dataset`, text mode) called the tokenizer once per document, built each row and its
all-ones `attention_mask` as Python lists, and then ran a second 16-worker map to filter rejection rows. The text map
is now batched (`build_text_batch_processor` in `halo/data/pipeline/text_rows.py`): one encode per batch, through the
Rust backend's `encode_batch_fast` for a Rust-backed HF tokenizer, which skips the character offsets the bake never
reads (`encode_texts` in `halo/model_loading/tokenizer_backend.py`; any other tokenizer keeps its own call), the ids
written as a typed `pa.Table` at the widths `datasets` already stores (int32 ids, and no attention mask:
the bake packs, and packing drops it), and the rows the filter would reject are never written, so text mode skips the
filter pass
(`halo/data/preprocessed/tokenization.py`). The map hands its 16 workers contiguous row ranges of about equal text
bytes instead of equal row counts (`coordinated_weighted_map`), so none waits on the shard with the most text. A raw-text bake reads a local parquet file
up to 1 GiB straight into memory instead of having it rewritten as an Arrow cache (`halo/data/sources/loading.py`,
opt-in; other callers load as before) on a second thread while the main thread loads the tokenizer, and a
single-rank bfd pack bins in one process with TRL's exact choices instead of forking 16 workers (`coordinated_pack`). The parent's heap is frozen for the
garbage collector while a multi-worker map forks its workers.
Map workers forked after the callable is built take it from inherited
memory instead of unpickling the tokenizer, and the map cache key hashes the tokenizer's own serialization instead of
a sorted re-dump (`halo/data/pipeline/coordinated_map.py`, `map_cache_key.py`). Nothing is tokenizer-specific: the
ids, rows, order and output schema are the base's for any tokenizer.

## Result

`nemotron-3.5-lightning-data-processing-cpu16`, rows per second over the whole pinned text sample, on 16 pinned CPUs (rows/s), 3 interleaved repeats per side after one discarded warm-up each, base `e4048dd7`: **3,496.0 → 6,628.7, +89.6 %**. Measured with the unmodified kit (`compare.py run` + `report`) in the public Halo image `blackwell-1.3.0`, on 16 pinned cores of a cloud host (CPU only, no GPU), under a pre-registered load gate; a second reviewer re-derived it from the raw. The inputs and batch_digests checks passed on every repeat. One point, the whole sample: 3,496.0 → 6,628.7.

Verified (public id fr-e3070669cd40); caveats: the CPU model was read on the same host after the run (the host's boot predates the run); an earlier run of this entry on a different shared host is not this result's evidence.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

CPU only, 16 pinned CPUs, no GPU; about 8 minutes (unverified) for the kit's `run` (base and head, 3 repeats each).

## What it builds on

Nothing outside Halo and its locked dependencies. The Rust fast-path encode, the byte-balanced row ranges, the in-memory and overlapped load,
the in-process pack, and the two map
changes (inherited map callable, cache-key hash) came from teammates' branches on other rows of the same category.

## Limits

The tokenizer's own Rust encode is most of what remains (about half of it in Nemotron's regex pre-tokenizer); this
change does not touch it. Chat, VLM and SFT modes keep their per-row maps. A multi-rank bake still
packs through the shared cache file, and a parquet input over 1 GiB still loads through `load_dataset`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Bobliuuu, 2026-12-02
