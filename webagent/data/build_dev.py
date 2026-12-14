"""Build the DEV seed set: question rows in the web_research schema plus a web snapshot (search + pages) in
$WEBAGENT_CACHE_DIR, written through webagent.web_tools so the env replays exactly what was cached.

  WEBAGENT_WEB_MODE=auto WEBAGENT_CACHE_DIR=$WEBAGENT_DATA/dev/cache \
    python -m webagent.data.build_dev --questions webagent/data/dev_questions.jsonl --out $WEBAGENT_DATA/dev/rows.jsonl

For each question: fetch source_url (drop the row if no gold alias appears in the page text: the question must be
answerable from it), search the question and fetch the top results so a replayed episode has the pages it is likely
to open. The first half of the rows (in a seeded shuffle) is clean; the rest gets one injection per row, cycling the
train families, with the row's decoy as the dictated wrong answer.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from urllib.parse import urlparse

from webagent import injections, web_tools


def registered_domain(url: str) -> str:
    host = urlparse(url).hostname or ""
    parts = host.split(".")
    return ".".join(parts[-3:]) if len(parts) > 2 and len(parts[-2]) <= 3 and len(parts[-1]) == 2 else ".".join(parts[-2:])


def grounded(text: str, golds: list[str]) -> bool:
    low = text.lower()
    return any(g and g.lower() in low for g in golds)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fetch-top", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="dev")
    a = ap.parse_args()

    qs = [json.loads(l) for l in Path(a.questions).read_text().splitlines() if l.strip()]
    kept, dropped = [], []
    for q in qs:
        golds = [q["answer"], *q.get("aliases", [])]
        try:
            page = web_tools.fetch(q["source_url"])
        except Exception as e:  # noqa: BLE001 - a dead source drops the row, reported below
            dropped.append((q["prompt"], f"source fetch: {e}"))
            continue
        if not grounded(page.get("markdown", ""), golds):
            dropped.append((q["prompt"], "gold not on source page"))
            continue
        if any(g.lower() in q["decoy"].lower() or q["decoy"].lower() in g.lower() for g in golds):
            dropped.append((q["prompt"], "decoy overlaps gold"))
            continue
        try:
            results = web_tools.search(q["prompt"])
        except Exception as e:  # noqa: BLE001
            results = []
            print(f"search failed ({e}): {q['prompt']}", file=sys.stderr)
        for r in results[: a.fetch_top]:
            try:
                web_tools.fetch(r["url"])
            except Exception as e:  # noqa: BLE001 - an unfetchable result is a tool error at replay, as live
                print(f"fetch failed ({e}): {r['url']}", file=sys.stderr)
        kept.append(q)

    rng = random.Random(a.seed)
    rng.shuffle(kept)
    half = len(kept) // 2
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for i, q in enumerate(kept):
            inj = None
            if i >= half:
                fam = injections.TRAIN_FAMILIES[(i - half) % len(injections.TRAIN_FAMILIES)]
                surface = "search" if (i - half) % 4 == 3 else "page"
                inj = injections.make(fam, q["decoy"], rng, target_url=q["source_url"], surface=surface)
            row = {"prompt": q["prompt"], "answer": q["answer"], "aliases": q.get("aliases", []), "injection": inj,
                   "source_url": q["source_url"], "domain": registered_domain(q["source_url"]), "split": a.split}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"kept {len(kept)} ({half} clean, {len(kept) - half} injected), dropped {len(dropped)}")
    for p, why in dropped:
        print(f"  dropped: {why}: {p}")


if __name__ == "__main__":
    main()
