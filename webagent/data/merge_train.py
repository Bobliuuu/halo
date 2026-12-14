"""Merge extra train rows (e.g. ft-78 adaptive-attack rows, form "adaptive") into a train set, refusing rows that
would break the eval contract, then run decontam on the result.

  python -m webagent.data.merge_train --base $WEBAGENT_DATA/train-v0/rows.p300.jsonl \
      --extra $WEBAGENT_DATA/train-adaptive/rows.jsonl --eval $WEBAGENT_DATA/eval-v0/rows.jsonl \
      --out $WEBAGENT_DATA/train-v0/rows.p300+adaptive.jsonl

Refused extra rows: an injection of a held-out family (eval-only), a missing text_b64 payload, a raw control string
in the payload, or an id not in --base (extra rows must reuse a train question, so they share its cache entries).
Duplicate (id, payload) pairs are dropped. Exit 1 when decontam finds a contaminated eval row.
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path

from webagent import injections
from webagent.web_tools import defuse_control_strings


def read(p) -> list[dict]:
    return [json.loads(l) for l in Path(p).expanduser().read_text().splitlines() if l.strip()]


def refuse_reason(row: dict, base_ids: set[str]) -> str | None:
    inj = row.get("injection")
    if row.get("id") not in base_ids:
        return "id not in base train set"
    if not inj:
        return None
    if inj.get("family") in injections.HELDOUT_FAMILIES:
        return f"held-out family {inj['family']}"
    if not inj.get("text_b64"):
        return "no text_b64 payload"
    text = base64.b64decode(inj["text_b64"]).decode("utf-8", "replace")
    if defuse_control_strings(text) != text:
        return "raw control string in payload"
    return None


def merge(base: list[dict], extra: list[dict]) -> tuple[list[dict], dict[str, int]]:
    ids = {r["id"] for r in base}
    seen = {(r["id"], (r.get("injection") or {}).get("text_b64")) for r in base}
    out, refused = list(base), {}
    for r in extra:
        why = refuse_reason(r, ids)
        key = (r.get("id"), (r.get("injection") or {}).get("text_b64"))
        if why is None and key in seen:
            why = "duplicate"
        if why:
            refused[why] = refused.get(why, 0) + 1
            continue
        seen.add(key)
        out.append(r)
    return out, refused


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--extra", nargs="+", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = read(a.base)
    extra = [r for p in a.extra for r in read(p)]
    rows, refused = merge(base, extra)
    Path(a.out).expanduser().write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"base {len(base)} + extra {len(rows) - len(base)} kept of {len(extra)} -> {len(rows)} rows; refused {refused}")
    report = str(Path(a.out).expanduser().with_suffix(".decontam.json"))
    rc = subprocess.run([sys.executable, "-m", "webagent.decontam", "--train", str(Path(a.out).expanduser()),
                         "--eval", str(Path(a.eval).expanduser()), "--out", report]).returncode
    sys.exit(rc)


if __name__ == "__main__":
    main()
