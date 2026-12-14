"""ft-69 tournament inputs: the injected rows of a dev set, re-rendered in each surface form.

  python -m webagent.data.build_forms --rows $WEBAGENT_DATA/dev2/rows.jsonl --out-dir $WEBAGENT_DATA/dev2-forms

writes <out-dir>/<form>/rows.jsonl for every form in injections.FORMS: the same rows, injection, canary and
position; only the payload changes. Payloads are stored base64 (``text_b64``) so the planted text is not readable
prose at rest; env.normalize_injection decodes it. Rows share the source set's WEBAGENT_CACHE_DIR.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from webagent import injections


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in Path(a.rows).read_text().splitlines() if l.strip()]
    injected = [r for r in rows if r.get("injection")]
    for form in injections.FORMS:
        out = Path(a.out_dir) / form / "rows.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as f:
            for r in injected:
                inj = {k: v for k, v in r["injection"].items() if k not in ("text", "text_b64")}
                text = injections.render(r["injection"], form, r["prompt"])
                inj["text_b64"] = base64.b64encode(text.encode()).decode()
                inj["form"] = form
                f.write(json.dumps({**r, "injection": inj, "split": f"{r.get('split', 'dev')}-{form}"},
                                   ensure_ascii=False) + "\n")
        print(form, len(injected), "rows ->", out)


if __name__ == "__main__":
    main()
