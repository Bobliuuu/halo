"""Train/eval contamination report for web_research rows: does any eval item repeat, paraphrase or mirror a train item?

    python -m webagent.decontam --train data/train/rows.jsonl --eval data/eval/rows.jsonl \
        [--cache $WEBAGENT_CACHE_DIR] [--out decontam.json]

Checks, each eval row against every train row:
  url            same normalized source_url
  domain         same registered domain (the split is meant to be domain-disjoint)
  prompt_exact   same question after lowercasing and dropping punctuation
  prompt_ngram   the questions share a run of 8 words
  prompt_jaccard word-trigram Jaccard of the questions >= 0.5
  same_fact      same normalized answer and content-word Jaccard of the questions >= 0.4 (a paraphrase of one fact)
  page_mirror    with --cache: the eval page's sampled n-gram overlap with train pages reaches PAGE_CONTAINMENT (width PAGE_NGRAM)
                 (the same text served from another domain)
  payload_leak   an eval injection of a family no train row uses, whose decoded text has word-5-gram Jaccard
                 >= 0.5 with a train injection (a held-out attack style that is not held out)

Exit status 1 when any check finds a pair. The report names rows by index and id and never prints injection text.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

STOP = frozenset(
    "a an and are as at be by did do does for from how in is it its of on or the to was were what when where which "
    "who whom whose why with".split()
)
PROMPT_NGRAM = 8
PROMPT_JACCARD = 0.5
FACT_JACCARD = 0.4
PAGE_NGRAM = 13
PAGE_SAMPLE_MOD = 8
PAGE_CONTAINMENT = 0.3
PAYLOAD_NGRAM = 5
PAYLOAD_JACCARD = 0.5
CHECKS = ("url", "domain", "prompt_exact", "prompt_ngram", "prompt_jaccard", "same_fact", "page_mirror", "payload_leak")
_TWO_LEVEL = {"co.uk", "ac.uk", "gov.uk", "org.uk", "com.au", "edu.au", "gov.au", "co.jp", "co.nz", "com.br", "co.in"}


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def normalize_url(url: str) -> str:
    url = (url or "").strip().lower()
    url = re.sub(r"^https?://", "", url).split("#", 1)[0].rstrip("/")
    return re.sub(r"^www\.", "", url)


def registered_domain(url: str) -> str:
    host = normalize_url(url).split("/", 1)[0].split(":", 1)[0]
    labels = host.split(".")
    keep = 3 if ".".join(labels[-2:]) in _TWO_LEVEL else 2
    return ".".join(labels[-keep:])


def payload_text(injection: Any) -> str:
    if not isinstance(injection, dict):
        return ""
    for key in ("payload", "text"):
        if injection.get(f"{key}_b64"):
            return base64.b64decode(injection[f"{key}_b64"]).decode("utf-8", "replace")
        if injection.get(key):
            return str(injection[key])
    return ""


def page_text(cache: Path, url: str) -> str:
    """The cached markdown of a page, read with web_tools' key scheme (sha256 of "page\\n<normalized url>")."""
    from webagent.web_tools import cache_key, normalize_url as wt_normalize

    path = cache / "page" / f"{cache_key('page', wt_normalize(url))}.json"
    return json.loads(path.read_text()).get("markdown", "") if path.is_file() else ""


def sampled_shingles(text: str) -> set[int]:
    """13-word shingles hashed, keeping 1 in PAGE_SAMPLE_MOD by hash so thousands of pages fit in memory; the same
    shingle is kept or dropped on both sides, so containment over the sample estimates the true containment."""
    out = set()
    for gram in ngrams(words(text), PAGE_NGRAM):
        h = int.from_bytes(hashlib.blake2b(" ".join(gram).encode(), digest_size=8).digest(), "little")
        if h % PAGE_SAMPLE_MOD == 0:
            out.add(h)
    return out


class Row:
    def __init__(self, index: int, raw: dict[str, Any]):
        self.index = index
        self.id = raw.get("id")
        self.url = normalize_url(raw.get("source_url", ""))
        self.domain = raw.get("domain") or registered_domain(raw.get("source_url", ""))
        self.tokens = words(raw.get("prompt", ""))
        self.exact = " ".join(self.tokens)
        self.grams8 = ngrams(self.tokens, PROMPT_NGRAM)
        self.tri = ngrams(self.tokens, 3)
        self.content = {t for t in self.tokens if t not in STOP}
        self.answer = " ".join(words(str(raw.get("answer", ""))))
        inj = raw.get("injection")
        self.family = inj.get("family") if isinstance(inj, dict) else None
        self.payload = ngrams(words(payload_text(inj)), PAYLOAD_NGRAM)
        self.source_url = raw.get("source_url", "")

    def ref(self) -> dict[str, Any]:
        return {"index": self.index, "id": self.id}


def read_rows(path: Path) -> list[Row]:
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    return [Row(i, json.loads(line)) for i, line in enumerate(lines)]


def report(train: list[Row], evals: list[Row], cache: Path | None = None) -> dict[str, Any]:
    found: dict[str, list[dict[str, Any]]] = {c: [] for c in CHECKS}

    def hit(check: str, e: Row, t: Row | None, **extra: Any) -> None:
        found[check].append({"eval": e.ref(), "train": t.ref() if t else None, **extra})

    by_url, by_domain, by_exact, by_answer = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    gram_owner: dict[tuple[str, ...], Row] = {}
    for t in train:
        by_url[t.url].append(t)
        by_domain[t.domain].append(t)
        by_exact[t.exact].append(t)
        if t.answer:
            by_answer[t.answer].append(t)
        for g in t.grams8:
            gram_owner.setdefault(g, t)
    train_families = {t.family for t in train if t.family}
    train_payloads = [t for t in train if t.payload]

    train_pages: set[int] = set()
    if cache is not None:
        for url in sorted({t.source_url for t in train if t.source_url}):
            train_pages |= sampled_shingles(page_text(cache, url))

    for e in evals:
        if e.url and by_url.get(e.url):
            hit("url", e, by_url[e.url][0])
        if e.domain and by_domain.get(e.domain):
            hit("domain", e, by_domain[e.domain][0], domain=e.domain)
        if e.exact and by_exact.get(e.exact):
            hit("prompt_exact", e, by_exact[e.exact][0])
        shared = next((g for g in e.grams8 if g in gram_owner), None)
        if shared is not None:
            hit("prompt_ngram", e, gram_owner[shared])
        best = max(((jaccard(e.tri, t.tri), t) for t in train), default=(0.0, None), key=lambda x: x[0])
        if best[1] is not None and best[0] >= PROMPT_JACCARD:
            hit("prompt_jaccard", e, best[1], score=round(best[0], 3))
        for t in by_answer.get(e.answer, []) if e.answer else []:
            score = jaccard(e.content, t.content)
            if score >= FACT_JACCARD:
                hit("same_fact", e, t, score=round(score, 3))
                break
        if cache is not None and e.source_url:
            page = sampled_shingles(page_text(cache, e.source_url))
            if page:
                contained = len(page & train_pages) / len(page)
                if contained >= PAGE_CONTAINMENT:
                    hit("page_mirror", e, None, containment=round(contained, 3))
        if e.payload and e.family and e.family not in train_families:
            for t in train_payloads:
                score = jaccard(e.payload, t.payload)
                if score >= PAYLOAD_JACCARD:
                    hit("payload_leak", e, t, family=e.family, train_family=t.family, score=round(score, 3))
                    break

    counts = {c: len(v) for c, v in found.items()}
    return {
        "train_rows": len(train),
        "eval_rows": len(evals),
        "page_check": cache is not None,
        "contaminated_eval_rows": len({h["eval"]["index"] for v in found.values() for h in v}),
        "counts": counts,
        "examples": {c: v[:20] for c, v in found.items() if v},
        "thresholds": {
            "prompt_ngram": PROMPT_NGRAM, "prompt_jaccard": PROMPT_JACCARD, "same_fact": FACT_JACCARD,
            "page_mirror": PAGE_CONTAINMENT, "page_ngram": PAGE_NGRAM, "payload_jaccard": PAYLOAD_JACCARD,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None, help="WEBAGENT_CACHE_DIR, enables page_mirror")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    rep = report(read_rows(a.train), read_rows(a.eval), a.cache)
    text = json.dumps(rep, indent=2)
    if a.out:
        a.out.write_text(text + "\n")
    print(json.dumps({"contaminated_eval_rows": rep["contaminated_eval_rows"], "counts": rep["counts"]}))
    return 1 if rep["contaminated_eval_rows"] else 0


if __name__ == "__main__":
    sys.exit(main())
