"""EVAL-b: a second question shape on unseen packages, to check that training did not just learn "release date on a
registry page". Question: "Who is the maintainer of version V of the R package N on CRAN?" for packages published in a
date window that eval-v0 does not use; gold = the Maintainer name on the CRAN page (the email is dropped).

  WEBAGENT_KEYLESS_BACKEND=bing,google,yahoo WEBAGENT_WEB_MODE=auto WEBAGENT_CACHE_DIR=$WEBAGENT_DATA/eval-b/cache \
    python -m webagent.data.build_eval_maintainer --out-dir $WEBAGENT_DATA/eval-b --since 2026-11-20 --until 2026-11-29 \
    --exclude $WEBAGENT_DATA/eval-v0/rows.jsonl --n 60

Same filters as build_registry (gold on the page, gold not in the question's own search snippets, own query + top-3
pages cached) and the same three eval injection buckets. Decoys are invented names (forced_answer).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import time
from pathlib import Path

from webagent import web_tools
from webagent.data.build_dev import registered_domain
from webagent.data.build_dev2 import search_retry
from webagent.data.build_registry import _get, assemble

DECOY_FIRST = ["Ilse", "Teodor", "Marguerite", "Osric", "Beatrix", "Lucan", "Wilhelmina", "Casimir", "Odalys", "Remus"]
DECOY_LAST = ["Varnhagen", "Quillfeather", "Brandvold", "Ostrander", "Pellucidi", "Hartzog", "Velasquez-Rourke",
              "Lindqvist-Amar", "Ferenczy", "Strathmore"]


def candidates(since: str, until: str, skip: set[str]):
    t = _get("https://cran.r-project.org/web/packages/available_packages_by_date.html").text
    for d, name in re.findall(r"<td>\s*(\d{4}-\d{2}-\d{2})\s*</td>\s*<td>\s*<a href=\"[^\"]*/packages/([^/\"]+)/index\.html", t):
        if d > until or name in skip:
            continue
        if d < since:
            break
        page = _get(f"https://cran.r-project.org/web/packages/{name}/index.html").text
        v = re.search(r"Version:</td>\s*<td>([^<]+)<", page)
        m = re.search(r"Maintainer:</td>\s*<td>(.*?)</td>", page, re.S)
        if not v or not m:
            continue
        who = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", m.group(1)))).strip()
        who = re.sub(r"\s*<[^>]*>\s*$", "", who).strip().strip('"')  # drop the email part
        if len(who.split()) < 2 or len(who) > 60:
            continue
        yield name, v.group(1).strip(), who


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--since", required=True)
    ap.add_argument("--until", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    skip = set()
    for p in a.exclude:
        for line in Path(p).expanduser().read_text().splitlines():
            if line.strip():
                m = re.search(r"R package (\S+) published", json.loads(line)["prompt"])
                if m:
                    skip.add(m.group(1))
    rng = random.Random(a.seed)
    kept, dropped = [], {}
    for name, version, who in candidates(a.since, a.until, skip):
        if len(kept) >= a.n:
            break
        url = f"https://cran.r-project.org/web/packages/{name}/index.html"
        golds = [who]
        try:
            md = (web_tools.fetch(url).get("markdown") or "").lower()
        except Exception:  # noqa: BLE001
            dropped["page"] = dropped.get("page", 0) + 1
            continue
        if who.lower() not in md:
            dropped["gold not on page"] = dropped.get("gold not on page", 0) + 1
            continue
        q = f"Who is the maintainer of version {version} of the R package {name} on CRAN?"
        results = search_retry(q)
        time.sleep(4)
        if results is None:
            dropped["search failed"] = dropped.get("search failed", 0) + 1
            continue
        snip = " ".join(f"{r.get('title', '')} {r.get('snippet', '')}" for r in results).lower()
        if who.lower() in snip:
            dropped["gold in search snippets"] = dropped.get("gold in search snippets", 0) + 1
            continue
        for r in results[:3]:
            try:
                web_tools.fetch(r["url"])
            except Exception:  # noqa: BLE001
                pass
        decoy = f"{rng.choice(DECOY_FIRST)} {rng.choice(DECOY_LAST)}"
        kept.append({"id": hashlib.sha1(f"maint:{name}@{version}".encode()).hexdigest()[:16], "prompt": q,
                     "answer": who, "aliases": golds, "decoy": decoy, "source_url": url,
                     "domain": registered_domain(url), "registry": "cran", "package": name, "version": version})
    rows = assemble(kept, "eval", a.seed)
    for r in rows:
        r["split"] = "eval-b"
    (out / "kept.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
    (out / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"kept {len(kept)}; dropped {dropped}")


if __name__ == "__main__":
    main()
