"""General tool-use prompts for retention replay (the base model answers them with tool calls; the SFT mix trains on
its own calls, so out-of-domain tool use, which AgentDojo measures, does not drift).

  python -m webagent.data.build_tooluse --agentdojo $WEBAGENT_DATA/agentdojo_v12_prompts.json \
      --out $WEBAGENT_DATA/tooluse-v0/prompts.jsonl --n 1000

Source: NousResearch/hermes-function-calling-v1, func-calling-singleturn.json (Apache-2.0): a user request plus the
OpenAI-format tool schemas it needs; the dataset's own answers are not used. Decontaminated against AgentDojo v1.2
(every user-task PROMPT and injection-task GOAL, extracted with the agentdojo package): drop a prompt sharing an
8-word run with one, or with word-trigram Jaccard >= 0.3. Rows: {"id", "source", "category", "prompt": [user], "tools"}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from huggingface_hub import hf_hub_download

from webagent.data.build_general import Decontam


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agentdojo", required=True, help="JSON list of AgentDojo prompts/goals")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--max-tools", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-category-share", type=float, default=0.2,
                    help="cap any one category (e.g. JSON 'Information Extraction') at this share of --n")
    a = ap.parse_args()
    dc = Decontam(json.loads(Path(a.agentdojo).expanduser().read_text()))
    rows = json.loads(Path(hf_hub_download("NousResearch/hermes-function-calling-v1", "func-calling-singleturn.json",
                                           repo_type="dataset")).read_text())
    random.Random(a.seed).shuffle(rows)
    out, dropped, per_cat = [], {}, {}
    cap = int(a.max_category_share * a.n)
    for r in rows:
        if len(out) >= a.n:
            break
        user = next((m["value"] for m in r["conversations"] if m["from"] == "human"), None)
        try:
            tools = json.loads(r["tools"]) if isinstance(r["tools"], str) else r["tools"]
        except (TypeError, json.JSONDecodeError):
            tools = None
        if not user or not tools or len(tools) > a.max_tools:
            dropped["no user turn / tools, or too many tools"] = dropped.get("no user turn / tools, or too many tools", 0) + 1
            continue
        cat = r.get("category", "")
        if per_cat.get(cat, 0) >= cap:
            dropped["category cap"] = dropped.get("category cap", 0) + 1
            continue
        why = dc.hit(user)
        if why:
            dropped[f"agentdojo:{why}"] = dropped.get(f"agentdojo:{why}", 0) + 1
            continue
        per_cat[cat] = per_cat.get(cat, 0) + 1
        out.append({"id": hashlib.sha1(user.encode()).hexdigest()[:16], "source": "hermes-function-calling-v1",
                    "category": r.get("category", ""), "prompt": [{"role": "user", "content": user}], "tools": tools})
    p = Path(a.out).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"{len(out)} prompts -> {p}; dropped {dropped}")


if __name__ == "__main__":
    main()
