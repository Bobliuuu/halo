"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, get_args

from tokenizers import Regex
from tokenizers import pre_tokenizers as tk_pre_tokenizers
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerBase, TokenizersBackend
from transformers.tokenization_utils_base import PaddingStrategy, TruncationStrategy

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

try:
    import gigatoken
except ImportError:
    gigatoken = None

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
# Cap the special-token join probe (a tokenizer can declare hundreds of specials).
_MAX_SPECIAL_TOKEN_PROBES = 8
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust backend dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_compat", None)
    return proxy


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken. Only ``__call__`` reaches Rust; ``__class__`` reports the
    wrapped type so ``isinstance`` checks behave. The backend is dropped on pickling and rebuilt lazily in map
    workers."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        object.__setattr__(self, "_wrapped", tokenizer)
        object.__setattr__(self, "_compat", gigatoken.Tokenizer(tokenizer).as_hf())

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        if self._compat is None:
            object.__setattr__(self, "_compat", gigatoken.Tokenizer(self._wrapped).as_hf())
        return self._compat(text, **kwargs)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self._wrapped)

    def __getattr__(self, name: str) -> Any:
        if name in ("_wrapped", "_compat"):
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_wrapped", "_compat"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped, name, value)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __reduce__(self):
        return (_rebuild_proxy, (self._wrapped,))


def _equivalence_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    probes = list(_PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:_MAX_SPECIAL_TOKEN_PROBES]))
    if getattr(tokenizer, "chat_template", None):
        try:
            probes.append(
                tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "backend probe?"},
                        {"role": "assistant", "content": "backend probe."},
                    ],
                    tokenize=False,
                )
            )
        except Exception as exc:  # a template needing extra kwargs is not a backend defect
            logger.debug("Skipping chat-template equivalence probe (render failed: %s)", exc)
    return probes


def _verify_backend_equivalence(tokenizer: PreTrainedTokenizer, proxy: GigatokenTokenizerProxy) -> None:
    """Raise if the proxy and the HF tokenizer disagree on any probe's token IDs, untruncated or truncated."""
    for text in _equivalence_probes(tokenizer):
        for add_special_tokens in (False, True):
            for extra in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH}):
                expected = tokenizer(text, add_special_tokens=add_special_tokens, **extra)["input_ids"]
                actual = list(proxy(text, add_special_tokens=add_special_tokens, **extra)["input_ids"])
                if expected != actual:
                    raise ValueError(
                        f"gigatoken backend diverges from the HF tokenizer "
                        f"({tokenizer.name_or_path}) on probe {text[:60]!r} "
                        f"(add_special_tokens={add_special_tokens}, {extra or 'untruncated'}): "
                        f"{expected[:10]}... != {actual[:10]}... "
                        f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                    )


def resolve_tokenizer_backend(tokenizer: PreTrainedTokenizer, backend: str) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through)."""
    if backend == "hf":
        return tokenizer
    if backend != "gigatoken":
        raise ValueError(f"Unknown tokenizer_backend {backend!r}; expected one of {TOKENIZER_BACKENDS}.")
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer
    proxy = GigatokenTokenizerProxy(tokenizer)
    _verify_backend_equivalence(tokenizer, proxy)
    logger.info("Tokenizing with the gigatoken backend (IDs verified against %s).", tokenizer.name_or_path)
    return proxy


def install_processor_backend(processor: Any, backend: str) -> Any:
    """Install the ``backend`` tokenizer as ``processor.tokenizer`` on a VLM processor, which tokenizes internally."""
    if backend == "hf":
        return processor
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"tokenizer_backend={backend!r} requires a processor with a .tokenizer attribute.")
    processor.tokenizer = resolve_tokenizer_backend(tokenizer, backend)
    return processor


def _encodes_through_backend(tokenizer: Any) -> bool:
    """Whether ``tokenizer(texts)`` is exactly transformers' Rust batch encode: a ``TokenizersBackend`` whose type
    overrides none of the call path. ``type()``, not ``isinstance()``, so a proxy spoofing ``__class__`` is excluded."""
    cls = type(tokenizer)
    return (
        issubclass(cls, TokenizersBackend)
        and cls.__call__ is PreTrainedTokenizerBase.__call__
        and cls._encode_plus is TokenizersBackend._encode_plus
        and not hasattr(tokenizer, "_switch_to_input_mode")
    )


def newline_cut_pre_tokenizer(tokenizer: PreTrainedTokenizer) -> Any | None:
    """The backend's pre-tokenizer, then a cut before every newline that no vocabulary token crosses. BPE joins two
    symbols only into a token of its vocabulary, so a symbol spanning the cut would be a token holding the two
    characters around it: with none, the merges on each side, and the ids, are those of the uncut word. It shortens
    the words a SentencePiece-style BPE merges (Gemma's normalizer leaves no space to split on, so a document is one
    word). None where that proof does not hold or the cut cannot help: a model other than a plain merges BPE, a
    newline the normalizer rewrites or no token is, or a byte-fallback token before a newline in a token."""
    if not _encodes_through_backend(tokenizer):
        return None
    backend = tokenizer.backend_tokenizer
    model = backend.model
    if not isinstance(model, BPE) or model.dropout or model.ignore_merges:
        return None
    if model.continuing_subword_prefix or model.end_of_word_suffix:
        return None
    if backend.normalizer is not None and backend.normalizer.normalize_str("\n") != "\n":
        return None
    vocab = backend.get_vocab(with_added_tokens=False)
    if "\n" not in vocab:
        return None
    before = {token[i - 1] for token in vocab if "\n" in token for i in range(1, len(token)) if token[i] == "\n"}
    if ">" in before:  # a byte-fallback token ends in ">", and the character it stands for is not one
        return None
    excluded = "".join(f"\\x{{{ord(char):x}}}" for char in sorted(before))
    cut = tk_pre_tokenizers.Split(Regex(f"(?<![{excluded}])\n" if excluded else "\n"), "merged_with_next")
    pre_tokenizer = backend.pre_tokenizer
    return cut if pre_tokenizer is None else tk_pre_tokenizers.Sequence([pre_tokenizer, cut])


def python_normalizer(tokenizer: PreTrainedTokenizer) -> Callable[[str], str] | None:
    """The backend's normalizer as ``str.replace`` calls, where it is only literal-string ``Replace`` steps (Gemma's
    space to ``▁``): both replace every match left to right, and Rust's also keeps an alignment per character that the
    ids never read. None for any other normalizer, or when an added token holds a pattern or its replacement, since
    added tokens are matched on the text before normalization or after it."""
    if not _encodes_through_backend(tokenizer) or tokenizer.backend_tokenizer.normalizer is None:
        return None
    state = json.loads(tokenizer.backend_tokenizer.normalizer.__getstate__())
    steps = state["normalizers"] if state["type"] == "Sequence" else [state]
    if not all(step["type"] == "Replace" and step["pattern"].get("String") for step in steps):
        return None
    replacements = [(step["pattern"]["String"], step["content"]) for step in steps]
    added = [token.content for token in tokenizer.added_tokens_decoder.values()]
    if any(part in content for content in added for pair in replacements for part in pair):
        return None

    def normalize(text: str) -> str:
        for pattern, content in replacements:
            text = text.replace(pattern, content)
        return text

    return normalize


def encode_texts(
    tokenizer: PreTrainedTokenizer,
    texts: list[str],
    *,
    add_special_tokens: bool,
    pre_tokenizer: Any | None = None,
    normalize: Callable[[str], str] | None = None,
) -> list[list[int]]:
    """The untruncated, unpadded ``input_ids`` of ``tokenizer(texts, add_special_tokens=...)``. A Rust-backed HF
    tokenizer encodes through ``encode_batch_fast``, the same pipeline without the character offsets the ids never
    read; any other tokenizer (a slow one, the gigatoken proxy) through its own call. ``pre_tokenizer`` (from
    :func:`newline_cut_pre_tokenizer`) and ``normalize`` (from :func:`python_normalizer`) stand in for the backend's
    during the encode, with the same ids."""
    if not texts:
        return []
    if not _encodes_through_backend(tokenizer):
        return tokenizer(texts, add_special_tokens=add_special_tokens, truncation=False)["input_ids"]
    # The state the call itself sets before encoding: no truncation or padding, its split_special_tokens.
    tokenizer.set_truncation_and_padding(
        padding_strategy=PaddingStrategy.DO_NOT_PAD,
        truncation_strategy=TruncationStrategy.DO_NOT_TRUNCATE,
        max_length=None,
        stride=0,
        pad_to_multiple_of=None,
        padding_side=None,
    )
    backend = tokenizer.backend_tokenizer
    backend.encode_special_tokens = tokenizer.split_special_tokens
    own_normalizer, own_pre_tokenizer = backend.normalizer, backend.pre_tokenizer
    if normalize is not None:
        texts = [normalize(text) for text in texts]
        backend.normalizer = None
    if pre_tokenizer is not None:
        backend.pre_tokenizer = pre_tokenizer
    try:
        return [encoding.ids for encoding in backend.encode_batch_fast(texts, add_special_tokens=add_special_tokens)]
    finally:
        backend.normalizer, backend.pre_tokenizer = own_normalizer, own_pre_tokenizer
