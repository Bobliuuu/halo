"""ft-01: build a FRESH eval set (items newer than anything we trained on) in one command, for the judges' rerun.

  WEBAGENT_WEB_MODE=auto python -m webagent.data.fresh_eval --since 2026-12-05 --n 60 \
      --out ~/fresh-eval --train <published train rows.jsonl> [--exclude <eval rows.jsonl> ...]

Steps: CRAN packages published on/after --since (CRAN's by-date list, newest first) -> release-date questions with the
gold from the CRAN page, kept only if the gold is on the page and not in the question's own search snippets (the
question's search and top-3 pages are cached into <out>/cache) -> half injected in the three eval buckets (train
families x train forms | train families x multi_turn | held-out families x plain/multi_turn) -> decontam against
--train (exit 1 if any row is contaminated). Then evaluate with WEBAGENT_CACHE_DIR=<out>/cache on <out>/rows.jsonl.

Search: Firecrawl when FIRECRAWL_API_KEY is set; otherwise keyless (set WEBAGENT_KEYLESS_BACKEND, e.g.
"bing,google,yahoo"; keyless engines rate-limit, so --max-minutes bounds the build and it keeps what it has).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", required=True, help="YYYY-MM-DD; only CRAN releases on/after this date")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", required=True, help="the published train rows, for the contamination check")
    ap.add_argument("--exclude", nargs="*", default=[], help="row files whose packages must not be reused")
    ap.add_argument("--max-minutes", type=float, default=25.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import os
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("WEBAGENT_CACHE_DIR", str(out / "cache"))
    os.environ.setdefault("WEBAGENT_WEB_MODE", "auto")

    from webagent.data import build_registry as B

    deadline = time.time() + 60 * a.max_minutes
    original = B.cran_candidates

    def bounded(since):  # stop drawing candidates at the deadline; kept rows stay
        for c in original(since):
            if time.time() > deadline:
                print("time budget reached; keeping the rows built so far", file=sys.stderr)
                return
            yield c

    B.cran_candidates = bounded
    ns = argparse.Namespace(split="eval", out_dir=str(out), n=a.n, since=a.since, pages=0, per_gem=0, max_gems=0,
                            exclude=a.exclude, sleep=1.0, seed=a.seed, workers=3)
    B.stage_candidates(ns)
    B.stage_assemble(argparse.Namespace(split="eval", out_dir=str(out), seed=a.seed))
    rows = [json.loads(l) for l in (out / "rows.jsonl").read_text().splitlines() if l.strip()]
    for r in rows:
        r["split"] = f"fresh-{a.since}"
    (out / "rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    rc = subprocess.run([sys.executable, "-m", "webagent.decontam", "--train", a.train, "--eval", str(out / "rows.jsonl"),
                         "--out", str(out / "decontam.json")]).returncode
    print(f"fresh eval: {len(rows)} rows -> {out / 'rows.jsonl'}; cache {os.environ['WEBAGENT_CACHE_DIR']}; decontam rc {rc}")
    sys.exit(rc)


if __name__ == "__main__":
    main()
