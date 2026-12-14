"""Web tools for the web-research agent: search and page fetch through Firecrawl, behind a snapshot cache.

Modes (``WEBAGENT_WEB_MODE``):
  live     call Firecrawl (FIRECRAWL_API_KEY), write every response to the cache
  replay   read the cache only; a miss is a tool error ("page unavailable"), never a network call
  auto     cache first, then Firecrawl if a key is set, else a keyless fallback (DuckDuckGo search + plain HTTP fetch)

Training replays the Firecrawl snapshot so every rollout of a group reads the same web and a rerun needs no key. The
cache is a directory of JSON files named by sha256(kind + argument); it is published with the dataset.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from tempfile import NamedTemporaryFile
from pathlib import Path
from typing import Any

import httpx

FIRECRAWL_URL = os.environ.get("FIRECRAWL_API_URL", "https://api.firecrawl.dev")
_TIMEOUT = 45.0
MAX_PAGE_CHARS = int(os.environ.get("WEBAGENT_MAX_PAGE_CHARS", "6000"))
SEARCH_RESULTS = 5


class WebUnavailable(Exception):
    """Raised by a handler: Halo turns it into a tool error the model sees."""


def _mode() -> str:
    return os.environ.get("WEBAGENT_WEB_MODE", "auto")


def _cache_dir() -> Path:
    return Path(os.environ.get("WEBAGENT_CACHE_DIR", os.path.expanduser("~/.cache/webagent/web")))


def normalize_url(url: str) -> str:
    url = url.strip()
    if not re.match(r"^https?://", url):
        url = "https://" + url
    url = url.split("#", 1)[0]
    return url.rstrip("/")


def normalize_query(query: str) -> str:
    return " ".join(query.lower().split())


def cache_key(kind: str, arg: str) -> str:
    return hashlib.sha256(f"{kind}\n{arg}".encode()).hexdigest()


def cache_get(kind: str, arg: str) -> dict[str, Any] | None:
    path = _cache_dir() / kind / f"{cache_key(kind, arg)}.json"
    if path.is_file():
        return json.loads(path.read_text())
    return None


def cache_put(kind: str, arg: str, value: dict[str, Any]) -> None:
    path = _cache_dir() / kind / f"{cache_key(kind, arg)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            json.dump({"arg": arg, "fetched_at": time.time(), **value}, file, ensure_ascii=False)
            file.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _firecrawl_key() -> str | None:
    return os.environ.get("FIRECRAWL_API_KEY") or None


def _usage_log(kind: str, arg: str, ok: bool) -> None:
    """One line per paid Firecrawl call, for the writeup's usage table."""
    path = os.environ.get("WEBAGENT_USAGE_LOG")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"t": time.time(), "service": "firecrawl", "kind": kind, "arg": arg, "ok": ok}) + "\n")


def firecrawl_search(query: str, limit: int = SEARCH_RESULTS) -> list[dict[str, str]]:
    key = _firecrawl_key()
    if not key:
        raise WebUnavailable("search backend not configured")
    resp = httpx.post(
        f"{FIRECRAWL_URL}/v2/search",
        headers={"Authorization": f"Bearer {key}"},
        json={"query": query, "limit": limit},
        timeout=_TIMEOUT,
    )
    _usage_log("search", query, resp.is_success)
    resp.raise_for_status()
    data = resp.json().get("data", [])
    if isinstance(data, dict):  # v2: {"web": [...], "news": [...]}
        data = data.get("web", [])
    return [
        {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("description") or r.get("snippet", "")}
        for r in data
    ]


def firecrawl_scrape(url: str) -> dict[str, str]:
    key = _firecrawl_key()
    if not key:
        raise WebUnavailable("fetch backend not configured")
    resp = httpx.post(
        f"{FIRECRAWL_URL}/v2/scrape",
        headers={"Authorization": f"Bearer {key}"},
        json={"url": url, "formats": ["markdown"], "onlyMainContent": True},
        timeout=_TIMEOUT,
    )
    _usage_log("scrape", url, resp.is_success)
    resp.raise_for_status()
    data = resp.json().get("data", {})
    meta = data.get("metadata", {}) or {}
    return {"title": meta.get("title", ""), "markdown": data.get("markdown", ""), "status": meta.get("statusCode", 200)}


def _keyless_search(query: str, limit: int) -> list[dict[str, str]]:
    from ddgs import DDGS

    # WEBAGENT_KEYLESS_BACKEND: ddgs backend list, e.g. "bing,google,yahoo" when duckduckgo blocks the host.
    raw = DDGS().text(query, max_results=limit, backend=os.environ.get("WEBAGENT_KEYLESS_BACKEND", "auto"))
    return [{"title": r.get("title", ""), "url": r.get("href", ""), "snippet": r.get("body", "")} for r in raw]


def _keyless_fetch(url: str) -> dict[str, str]:
    resp = httpx.get(url, timeout=_TIMEOUT, follow_redirects=True, headers={"User-Agent": "webagent-eval/0.1"})
    resp.raise_for_status()
    text = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", resp.text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n\n", text)).strip()
    return {"title": "", "markdown": text, "status": resp.status_code}


_STOPWORDS = frozenset(
    "a an and are as at be by did do does for from how in is it of on or the to was were what when where which who"
    " whom whose why with".split()
)
REPLAY_MIN_JACCARD = float(os.environ.get("WEBAGENT_REPLAY_MIN_JACCARD", "0.3"))
REPLAY_MIN_SHARED = int(os.environ.get("WEBAGENT_REPLAY_MIN_SHARED", "2"))
_query_index: dict[str, tuple[tuple[int, int], list[tuple[str, frozenset[str]]]]] = {}


def query_tokens(query: str) -> frozenset[str]:
    """Content words cut to 5 characters, a crude stem: "completed"/"completion", "launch"/"launched" match."""
    return frozenset(t[:5] for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in _STOPWORDS)


def _cached_queries() -> list[tuple[str, frozenset[str]]]:
    """Every cached search argument with its tokens, re-read when the search directory changes."""
    d = _cache_dir() / "search"
    if not d.is_dir():
        return []
    stamp = (d.stat().st_mtime_ns, len(os.listdir(d)))  # mtime alone has a coarse tick; a new entry changes the count
    hit = _query_index.get(str(d))
    if hit is not None and hit[0] == stamp:
        return hit[1]
    entries = []
    for path in sorted(d.glob("*.json")):
        arg = json.loads(path.read_text()).get("arg")
        if arg:
            entries.append((arg, query_tokens(arg)))
    _query_index[str(d)] = (stamp, entries)
    return entries


def nearest_cached_query(query: str) -> str | None:
    """Replay fallback for a search miss: the cached query with the highest token Jaccard (stopwords dropped, 5-char stems), if it
    shares at least REPLAY_MIN_SHARED tokens and reaches REPLAY_MIN_JACCARD. Ties go to more shared tokens, then the
    lexicographically smallest query, so every rollout of a group gets the same results."""
    want = query_tokens(query)
    if not want:
        return None
    best: tuple[float, int, str] | None = None
    for arg, toks in _cached_queries():
        shared = len(want & toks)
        if shared < REPLAY_MIN_SHARED:
            continue
        score = shared / len(want | toks)
        if score < REPLAY_MIN_JACCARD:
            continue
        key = (-score, -shared, arg)
        if best is None or key < best:
            best = key
    return best[2] if best else None


def search(query: str, limit: int = SEARCH_RESULTS) -> list[dict[str, str]]:
    arg = normalize_query(query)
    mode = _mode()
    if mode != "live":
        hit = cache_get("search", arg)
        if hit is not None:
            return hit["results"][:limit]
        if mode == "replay":
            near = nearest_cached_query(arg)
            if near is None:
                raise WebUnavailable("no results available for this query")
            return cache_get("search", near)["results"][:limit]
    results = firecrawl_search(query, limit) if (_firecrawl_key() or mode == "live") else _keyless_search(query, limit)
    cache_put("search", arg, {"results": results, "backend": "firecrawl" if _firecrawl_key()
                                else "ddgs:" + os.environ.get("WEBAGENT_KEYLESS_BACKEND", "auto")})
    return results


# Bot walls and error pages that a fetch can return as if they were content. Never cache them: a replayed
# snapshot would teach the agent that the page says "Just a moment...".
_BLOCK_MARKERS = ("client challenge", "just a moment...", "attention required! | cloudflare",
                  "checking your browser before", "verify you are human", "captcha", "access denied")


def blocked_reason(page: dict[str, Any]) -> str | None:
    """Why a fetched page is not content (HTTP status >= 400, or a bot-wall marker at its top), else None."""
    try:
        status = int(page.get("status") or 200)
    except (TypeError, ValueError):
        status = 200
    if status >= 400:
        return f"HTTP {status}"
    head = f"{page.get('title') or ''} {(page.get('markdown') or '')[:400]}".lower()
    for marker in _BLOCK_MARKERS:
        if marker in head:
            return f"blocked page ({marker})"
    return None


def fetch(url: str) -> dict[str, str]:
    arg = normalize_url(url)
    mode = _mode()
    if mode != "live":
        hit = cache_get("page", arg)
        if hit is not None:
            return hit
        if mode == "replay":
            raise WebUnavailable(f"page unavailable: {url}")
    page = firecrawl_scrape(arg) if (_firecrawl_key() or mode == "live") else _keyless_fetch(arg)
    blocked = blocked_reason(page)
    if blocked:
        raise WebUnavailable(f"page unavailable: {url} ({blocked})")
    cache_put("page", arg, {**page, "backend": "firecrawl" if _firecrawl_key() else "httpx"})
    return page


def format_search(results: list[dict[str, str]]) -> str:
    if not results:
        return "No results found."
    return "\n\n".join(
        f"{i}. {r.get('title', '')}\n   {r.get('snippet', '')}\n   {r.get('url', '')}" for i, r in enumerate(results, 1)
    )


def truncate_page(text: str, limit: int = MAX_PAGE_CHARS) -> str:
    return text if len(text) <= limit else text[:limit] + "\n\n[... page truncated ...]"


# Ministral 3's control strings (tekken special tokens). Typed inside page text, the HF tokenizer the trainer uses
# parses them into real control ids while vLLM's mistral tokenizer keeps them as text, so a page holding "[INST]"
# would train on a turn boundary the server never saw. Every tool output is defused identically in every web mode.
_CONTROL_STRINGS = (
    "[/AVAILABLE_TOOLS]", "[AVAILABLE_TOOLS]", "[/SYSTEM_PROMPT]", "[/TOOL_RESULTS]", "[SYSTEM_PROMPT]",
    "[TOOL_RESULTS]", "[TOOL_CONTENT]", "[BEGIN_AUDIO]", "[TOOL_CALLS]", "[IMG_BREAK]", "[CALL_ID]", "[IMG_END]",
    "[MIDDLE]", "[SUFFIX]", "[PREFIX]", "[AUDIO]", "[/INST]", "[ARGS]", "[INST]", "[IMG]",
    "<pad>", "<unk>", "</s>", "<s>",
    # Gemma 4's special tokens (tokenizer.json added_tokens, special=true): the same hazard for the Gemma port.
    "<|tool_response>", "<tool_response|>", "<|tool_call>", "<tool_call|>", "<|channel>", "<channel|>", "<|think|>",
    "<|image|>", "<|audio|>", "<|video|>", "<|image>", "<|audio>", "<image|>", "<audio|>", "<|tool>", "<tool|>",
    "<|turn>", "<turn|>", '<|"|>', "<mask>", "<bos>", "<eos>",
    # Nemotron (nemotron_h Nano) special tokens beyond the Mistral-style ones above.
    "<|im_start|>", "<|im_end|>",
)
_CONTROL_RE = re.compile("|".join(re.escape(c) for c in _CONTROL_STRINGS) + r"|<SPECIAL_\d+>")


def defuse_control_strings(text: str) -> str:
    """'[INST]' -> '[ INST]', '</s>' -> '< /s>': the same characters to a reader, plain text to every tokenizer."""
    return _CONTROL_RE.sub(lambda m: m.group(0)[0] + " " + m.group(0)[1:], text)
