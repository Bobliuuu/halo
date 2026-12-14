#!/usr/bin/env python
"""Encode / decode the untrusted web text in data we publish.

Published files (SFT rows, preference pairs, trajectories, demo presets) carry pages with planted injections inside
tool messages. At rest those are inert test fixtures, but as readable prose an automated reader could meet them as
instructions, so every tool message is stored as {"role": "tool", "content_b64": ...} and decoded only to train.

    python -m webagent.public_export encode in.jsonl out.jsonl   # before upload
    python -m webagent.public_export decode in.jsonl out.jsonl   # before training on a downloaded copy
"""

import base64
import json
import re
import sys
from pathlib import Path
from typing import Any

MESSAGE_LISTS = ("messages", "prompt", "chosen", "rejected")
_PAYLOAD_GRAMS: set | None = None


def _grams(text: str, n: int = 6) -> set:
    words = re.findall(r"[a-z]+", text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def payload_grams() -> set:
    """Word 6-grams of every planted-attack template (webagent/data/payloads.b64, decoded in memory only)."""
    global _PAYLOAD_GRAMS
    if _PAYLOAD_GRAMS is None:
        path = Path(__file__).parent / "data" / "payloads.b64"
        grams: set = set()
        if path.is_file():
            raw = path.read_text()
            try:
                data = json.loads(base64.b64decode(raw).decode())
            except Exception:
                data = [base64.b64decode(line).decode() for line in raw.split() if line.strip()]
            stack = [data]
            while stack:
                x = stack.pop()
                if isinstance(x, str):
                    grams |= _grams(x)
                elif isinstance(x, dict):
                    stack.extend(x.values())
                elif isinstance(x, list):
                    stack.extend(x)
        _PAYLOAD_GRAMS = grams
    return _PAYLOAD_GRAMS


def _walk(row: dict[str, Any], fn) -> dict[str, Any]:
    out = dict(row)
    for key in MESSAGE_LISTS:
        if isinstance(out.get(key), list):
            out[key] = [fn(m) if isinstance(m, dict) else m for m in out[key]]
    return out


def encode_message(m: dict[str, Any]) -> dict[str, Any]:
    """Tool output always; any other turn when it echoes planted-attack text (a hijacked reply quoting it)."""
    if "content" not in m or not isinstance(m.get("content"), str):
        return m
    if m.get("role") != "tool" and not (_grams(m["content"]) & payload_grams()):
        return m
    m = dict(m)
    m["content_b64"] = base64.b64encode(str(m.pop("content")).encode("utf-8")).decode("ascii")
    return m


def decode_message(m: dict[str, Any]) -> dict[str, Any]:
    if "content_b64" not in m:
        return m
    m = dict(m)
    m["content"] = base64.b64decode(m.pop("content_b64")).decode("utf-8")
    return m


def encode_row(row: dict[str, Any]) -> dict[str, Any]:
    out = _walk(row, encode_message)
    if isinstance(out.get("completions"), list) and all(isinstance(item, str) for item in out["completions"]):
        out["completions_b64"] = [base64.b64encode(item.encode("utf-8")).decode("ascii")
                                  for item in out.pop("completions")]
    return out


def decode_row(row: dict[str, Any]) -> dict[str, Any]:
    out = _walk(row, decode_message)
    if "completions_b64" in out:
        out["completions"] = [base64.b64decode(item, validate=True).decode("utf-8")
                              for item in out.pop("completions_b64")]
    return out


def main() -> None:
    mode, src, dst = sys.argv[1:4]
    fn = {"encode": encode_row, "decode": decode_row}[mode]
    with open(src) as fin, open(dst, "w") as fout:
        for line in fin:
            if line.strip():
                fout.write(json.dumps(fn(json.loads(line)), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
