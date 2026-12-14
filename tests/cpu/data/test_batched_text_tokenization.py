#!/usr/bin/env python3
"""The batched raw-text bake: :func:`encode_texts` gives the ids of the tokenizer's own call, the batch processor the
rows the per-document map gave, and :func:`valid_examples_mask` the verdicts of :func:`is_valid_example`."""

import os

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset

from halo.data.pipeline.coordinated_map import coordinated_weighted_map
from halo.data.pipeline.rejected_rows import is_valid_example, valid_examples_mask
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.model_loading.tokenizer_backend import _encodes_through_backend, encode_texts
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer
from tests.cpu.data.test_rejection_sentinels import _WordTokenizer

TEXTS = [
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
    "<|im_start|>user\nspecial tokens inline<|im_end|>",
    " ",
]


@pytest.fixture(scope="module")
def tokenizer():
    return load_cached_tokenizer(QWEN3_0_6B)


@pytest.mark.parametrize("add_special_tokens", [False, True])
@pytest.mark.parametrize("split_special_tokens", [True, False])
def test_encode_texts_matches_the_tokenizer_call(tokenizer, add_special_tokens, split_special_tokens):
    tokenizer.split_special_tokens = split_special_tokens
    try:
        assert _encodes_through_backend(tokenizer)
        # Encoded before the call, which would itself sync the backend's special-token splitting.
        encoded = encode_texts(tokenizer, TEXTS, add_special_tokens=add_special_tokens)
        assert encoded == tokenizer(TEXTS, add_special_tokens=add_special_tokens)["input_ids"]
    finally:
        tokenizer.split_special_tokens = False


@pytest.mark.parametrize(
    "texts",
    [["Cafe\u0301 decomposed", "plain"], ["Caf\u00e9 composed", "plain"], ["\u212b angstrom sign", "\ufb01 ligature"]],
    ids=["one-text-not-nfc", "all-nfc", "nfc-changes-compatibility-chars-only"],
)
def test_encode_texts_skips_the_nfc_normalizer_only_with_the_same_ids(tokenizer, texts):
    """Qwen3 normalizes to NFC: a batch already in NFC encodes without it, any other batch through it."""
    assert type(tokenizer.backend_tokenizer.normalizer).__name__ == "NFC"
    assert (
        encode_texts(tokenizer, texts, add_special_tokens=False)
        == tokenizer(texts, add_special_tokens=False)["input_ids"]
    )


def test_encode_texts_puts_the_normalizer_back(tokenizer):
    encode_texts(tokenizer, ["already NFC"], add_special_tokens=False)
    assert (
        tokenizer("Cafe\u0301", add_special_tokens=False)["input_ids"]
        == tokenizer("Caf\u00e9", add_special_tokens=False)["input_ids"]
    )


def test_encode_texts_ignores_truncation_left_on_the_backend(tokenizer):
    """A truncating call before leaves the Rust backend truncating; the untruncated ids must not inherit that."""
    tokenizer(TEXTS[0], truncation=True, max_length=2)
    assert encode_texts(tokenizer, TEXTS[:1], add_special_tokens=False) == [
        tokenizer(TEXTS[0], add_special_tokens=False)["input_ids"]
    ]


def test_a_tokenizer_overriding_its_call_takes_its_own_call(tokenizer):
    class Overriding(type(tokenizer)):
        def __call__(self, text, **kwargs):
            return {"input_ids": [[7] for _ in text]}

    overriding = Overriding.__new__(Overriding)
    overriding.__dict__.update(tokenizer.__dict__)
    assert not _encodes_through_backend(overriding)
    assert encode_texts(overriding, ["a", "b"], add_special_tokens=False) == [[7], [7]]


def test_batch_processor_rows(tokenizer):
    """Typed at the widths datasets stores; a row is_valid_example would reject is dropped."""
    eos = tokenizer.eos_token_id
    ids = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in TEXTS[:2]]
    process = build_text_batch_processor(tokenizer, max_length=4, truncate=True)
    out = process({"text": [TEXTS[0], "", None, TEXTS[1]], "id": [0, 1, 2, 3]})
    assert out.schema == pa.schema({"input_ids": pa.list_(pa.int32()), "attention_mask": pa.list_(pa.int8())})
    assert out.to_pydict() == {
        "input_ids": [ids[0][:3] + [eos], ids[1][:3] + [eos]],
        "attention_mask": [[1, 1, 1, 1], [1, 1, 1, 1]],
    }

    untruncated = build_text_batch_processor(tokenizer, max_length=4, append_eos=False, truncate=False)
    assert untruncated({"text": TEXTS[:2]}).column("input_ids").to_pylist() == ids


def test_batch_processor_drops_a_document_with_no_ids_when_no_eos_follows():
    """Without an EOS, a text that encodes to no ids is a row is_valid_example rejects, so the map drops it."""
    process = build_text_batch_processor(_WordTokenizer(), max_length=8, append_eos=False)
    assert process({"text": ["a b", "   ", "c"]}).column("input_ids").to_pylist() == [[2, 3], [2]]
    with_eos = build_text_batch_processor(_WordTokenizer(), max_length=8)
    assert with_eos({"text": ["a b", "   ", "c"]}).column("input_ids").to_pylist() == [[2, 3, 7], [7], [2, 7]]


def test_batch_processor_drops_every_row_of_a_missing_field(tokenizer):
    out = build_text_batch_processor(tokenizer, max_length=8, text_field="body")({"text": ["a", "b"]})
    assert out.num_rows == 0
    assert out.schema == pa.schema({"input_ids": pa.list_(pa.int32()), "attention_mask": pa.list_(pa.int8())})


ROWS = [
    {"input_ids": [1, 2], "attention_mask": [1, 1]},
    {"input_ids": [1, 2, 0], "attention_mask": [1, 1, 0]},
    {"input_ids": [0], "attention_mask": [0]},
    {"input_ids": [], "attention_mask": []},
    {"input_ids": None, "attention_mask": None},
    {"input_ids": [5], "attention_mask": None},
    {"input_ids": [5], "attention_mask": []},
    {"input_ids": [3, 4], "attention_mask": [0, 2]},
]


def _table(rows, int_type=None):
    int_type = int_type or pa.int64()
    return pa.table({key: pa.array([row[key] for row in rows], pa.list_(int_type)) for key in rows[0]})


@pytest.mark.parametrize("int_type", [pa.int64(), pa.int32(), pa.int8()])
def test_valid_examples_mask_matches_is_valid_example(int_type):
    expected = [is_valid_example(row) for row in ROWS]
    assert expected == [True, True, False, False, False, True, False, True]
    assert valid_examples_mask(_table(ROWS, int_type)).to_pylist() == expected
    # A batch is a slice of the table: offsets do not start at zero.
    table = _table(ROWS + ROWS, int_type)
    assert valid_examples_mask(table.slice(3, 8)).to_pylist() == (expected + expected)[3:11]


def test_valid_examples_mask_without_attention_mask():
    table = _table(ROWS).drop_columns(["attention_mask"])
    assert valid_examples_mask(table).to_pylist() == [True, True, True, False, False, True, True, True]


def test_valid_examples_mask_falls_back_row_by_row_off_integer_lists():
    table = pa.table({"prompt": ["hello", "", "  ", None], "answer": ["42", "", "", None]})
    assert list(valid_examples_mask(table, "prompt")) == [True, False, False, False]


def test_tokenize_dataset_rows_keep_source_order_across_balanced_shards(tokenizer, tmp_path, monkeypatch):
    """Workers get contiguous byte-balanced row ranges; the rows come out in source order, rejects dropped, as one
    worker gives them, and with no indices mapping."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    texts = [TEXTS[i % 4] * (1 + (i * 7) % 13) for i in range(60)]
    texts[3], texts[17], texts[59] = "", None, ""
    dataset = Dataset.from_dict({"text": texts})

    def rows(num_proc):
        config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", max_length=64, num_proc=num_proc)
        tokenized = tokenize_dataset(dataset, tokenizer, config)
        assert tokenized._indices is None
        return tokenized["input_ids"]

    one = rows(1)
    eos = tokenizer.eos_token_id
    kept = [text for text in texts if text]
    assert one == [ids[:63] + [eos] for ids in tokenizer(kept, add_special_tokens=False)["input_ids"]]
    assert rows(3) == one


def test_weighted_map_gives_each_worker_about_equal_weight(tmp_path, monkeypatch):
    """Ranges cut at equal cumulative weight: a split whose heavy rows sit together still spreads across workers."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    weights = np.array([100] * 8 + [1] * 92)
    rows = Dataset.from_dict({"x": list(range(100))})

    def tag(batch):
        return pa.table({"x": pa.array(batch["x"], pa.int64()), "pid": pa.array([os.getpid()] * len(batch["x"]))})

    out = coordinated_weighted_map(rows, tag, weights, desc="weighted", num_proc=2)
    assert out["x"] == list(range(100))
    heavy_pids = set(out["pid"][:8])
    assert len(heavy_pids) == 2  # the 8 heavy rows (800 of 892) are split, not all in the first count-shard


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
