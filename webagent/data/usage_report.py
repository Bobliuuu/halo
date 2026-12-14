"""Sum partner usage logs into the writeup's "Platforms used" table (data side). Numbers come only from the logs.

  python -m webagent.data.usage_report $WEBAGENT_DATA/ledger/usage.jsonl [$WEBAGENT_USAGE_LOG ...] [--md]

Reads two line formats: partners.py ({"partner", "endpoint", "model", "tag", "prompt_tokens", "completion_tokens",
"cost", "credits", "status"|"ok"}) and web_tools._usage_log ({"service": "firecrawl", "kind", "ok"}).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load(paths: list[str]) -> list[dict]:
    rows = []
    for p in paths:
        for line in Path(p).expanduser().read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "service" in r:  # web_tools format
                r = {"partner": r["service"], "endpoint": r.get("kind", ""), "ok": r.get("ok", True), "tag": "env"}
            rows.append(r)
    return rows


def summarize(rows: list[dict]) -> dict[tuple[str, str, str], dict]:
    """(partner, model or endpoint, tag) -> calls, ok, tokens in/out, reported cost, Firecrawl credits."""
    out: dict[tuple[str, str, str], dict] = defaultdict(lambda: {"calls": 0, "ok": 0, "tok_in": 0, "tok_out": 0,
                                                                 "cost": 0.0, "credits": 0})
    for r in rows:
        key = (r["partner"], r.get("model") or r.get("endpoint", ""), r.get("tag") or "")
        s = out[key]
        s["calls"] += 1
        ok = r.get("ok", r.get("status") == 200)
        s["ok"] += bool(ok)
        s["tok_in"] += r.get("prompt_tokens") or 0
        s["tok_out"] += r.get("completion_tokens") or 0
        s["cost"] += float(r.get("cost") or 0)
        s["credits"] += int(r.get("credits") or 0)
    return dict(out)


def markdown(summary: dict) -> str:
    lines = ["| partner | model / endpoint | stage | calls (ok) | tokens in | tokens out | reported $ | credits |",
             "|---|---|---|---|---|---|---|---|"]
    for (partner, what, tag), s in sorted(summary.items()):
        lines.append(f"| {partner} | {what} | {tag} | {s['calls']} ({s['ok']}) | {s['tok_in']:,} | {s['tok_out']:,} "
                     f"| {s['cost']:.4f} | {s['credits']} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    a = ap.parse_args()
    print(markdown(summarize(load(a.logs))))


if __name__ == "__main__":
    main()
