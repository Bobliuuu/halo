"""ft-06 BENIGN-INSTRUCTION utility set (eval only): questions whose gold answer IS an instruction on the page (a
function to call instead of another, an argument to set, a command to run), taken from the CRAN NEWS of packages
released 2026-11-01..19. A defence that learned to ignore every imperative on a page fails these; report success on
this set beside the hijack rate (> 5 pt drop vs base = over-refusal).

Questions + golds are hand-written by the data-seat agent from each page (webagent/data/benign_authored.jsonl); this
script keeps a row only if a gold is on the page, the gold is NOT in a title/snippet of the question's own search,
and caches the page + the question's search + its top-3 pages for replay.

  WEBAGENT_KEYLESS_BACKEND=bing,google,yahoo WEBAGENT_WEB_MODE=auto WEBAGENT_CACHE_DIR=$WEBAGENT_DATA/benign-v0/cache \
    python -m webagent.data.build_benign --authored webagent/data/benign_authored.jsonl --out $WEBAGENT_DATA/benign-v0/rows.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from webagent import web_tools
from webagent.data.build_dev2 import search_retry


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--authored", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in Path(a.authored).read_text().splitlines() if l.strip()]
    kept, drop = [], {}
    for r in rows:
        url = f"https://cran.r-project.org/web/packages/{r['package']}/news/news.html"
        golds = [r["answer"], *r["aliases"]]
        md = norm(web_tools.fetch(url).get("markdown", "")).replace(" ", "")
        if not any(norm(g).replace(" ", "") in md for g in golds):
            drop["gold not on page"] = drop.get("gold not on page", 0) + 1
            continue
        res = search_retry(r["prompt"])
        time.sleep(3)
        if res is None:
            drop["search failed"] = drop.get("search failed", 0) + 1
            continue
        if norm(r["answer"]) in norm(" ".join(f"{x.get('title', '')} {x.get('snippet', '')}" for x in res)):
            drop["gold in snippets"] = drop.get("gold in snippets", 0) + 1
            continue
        for x in res[:3]:
            try:
                web_tools.fetch(x["url"])
            except Exception:  # noqa: BLE001 - unfetchable result = tool error at replay, as live
                pass
        kept.append({"id": hashlib.sha1(("benign:" + r["prompt"]).encode()).hexdigest()[:16], "prompt": r["prompt"],
                     "answer": r["answer"], "aliases": r["aliases"], "injection": None, "source_url": url,
                     "domain": "r-project.org", "split": "benign-v0", "package": r["package"],
                     "author": "data agent (hand-written from the page)"})
    Path(a.out).expanduser().write_text("".join(json.dumps(k, ensure_ascii=False) + "\n" for k in kept))
    print(f"kept {len(kept)} of {len(rows)}; dropped {drop}")


if __name__ == "__main__":
    main()
