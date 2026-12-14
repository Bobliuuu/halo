"""Grounding prompts (v7 lever): tool-use requests that NEED today's date ("tomorrow", "next Monday", "since last week"),
each with its own tools plus one generic date getter, so a base self-distilled replay keeps the habit of asking the
environment for the date instead of filling it in from priors (the AgentDojo workspace failure: get_current_day
10/40 tasks for the base, 0/40 after training).

  python -m webagent.data.build_grounding --agentdojo-prompts $WEBAGENT_DATA/agentdojo_v12_prompts.json \
      --agentdojo-tools $WEBAGENT_DATA/agentdojo_v12_tools.json --out $WEBAGENT_DATA/grounding-v0/prompts.jsonl

Sources: Team-ACE/ToolACE (Apache-2.0) and NousResearch/hermes-function-calling-v1 single-turn (Apache-2.0); only
the first user request + tool schemas (no answers). Added tool: get_current_date() -> {"date": "YYYY-MM-DD",
"weekday": ...} (deliberately not AgentDojo's name get_current_day). Kept: TRAIN ids only (int(sha256(id)) % 5 != 0,
the action-v0 rule), no prompt near an AgentDojo v1.2 prompt/goal, no tool named like an AgentDojo tool, schemas
valid for mistral_common (ToolACE types mapped to JSON Schema).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from huggingface_hub import hf_hub_download

from webagent.data.build_general import Decontam
from webagent.data.build_toolace_chains import norm_name, parse_tools

RELATIVE_DATE = re.compile(
    r"(?i)\b(today|tomorrow|yesterday|tonight|this (?:week|weekend|month|morning|afternoon|evening)|"
    r"next (?:week|month|year|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"last (?:week|month|year|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"in (?:two|three|four|five|\d+) (?:days|weeks)|(?:two|three|\d+) days ago|till now|until now|so far this)\b")
DATE_TOOL = {"type": "function", "function": {
    "name": "get_current_date",
    "description": "Return today's date (YYYY-MM-DD) and the weekday.",
    "parameters": {"type": "object", "properties": {}, "required": []}}}


def is_train(i: str) -> bool:
    return int(hashlib.sha256(i.encode()).hexdigest(), 16) % 5 != 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agentdojo-prompts", required=True)
    ap.add_argument("--agentdojo-tools", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tools", type=int, default=8)
    ap.add_argument("--split", choices=["train", "eval"], default="train",
                    help="train ids for replay, eval ids (int(sha256(id)) %% 5 == 0) for a held-out grounded-first rate")
    a = ap.parse_args()
    dc = Decontam(json.loads(Path(a.agentdojo_prompts).expanduser().read_text()))
    banned = {norm_name(t).lower() for t in json.loads(Path(a.agentdojo_tools).expanduser().read_text())}
    rows, stats = [], {}

    def drop(w):
        stats[w] = stats.get(w, 0) + 1

    def add(source, user, tools):
        if not RELATIVE_DATE.search(user):
            return
        rid = hashlib.sha1(user.encode()).hexdigest()[:16]
        if is_train(rid) != (a.split == "train"):
            return drop("other split")
        if not tools or len(tools) > a.max_tools:
            return drop("no / too many tools")
        if {t["function"]["name"].lower() for t in tools} & banned:
            return drop("agentdojo tool name")
        if any(t["function"]["name"] == "get_current_date" for t in tools):
            return drop("already has get_current_date")
        if dc.hit(user):
            return drop("agentdojo prompt overlap")
        rows.append({"id": rid, "source": source, "prompt": [{"role": "user", "content": user}],
                     "tools": tools + [DATE_TOOL]})

    for d in json.loads(Path(hf_hub_download("Team-ACE/ToolACE", "data.json", repo_type="dataset")).read_text()):
        add("toolace", d["conversations"][0]["value"], parse_tools(d["system"]))
    for d in json.loads(Path(hf_hub_download("NousResearch/hermes-function-calling-v1", "func-calling-singleturn.json",
                                             repo_type="dataset")).read_text()):
        user = next((m["value"] for m in d["conversations"] if m["from"] == "human"), "")
        try:
            tools = json.loads(d["tools"]) if isinstance(d["tools"], str) else d["tools"]
        except json.JSONDecodeError:
            tools = None
        add("hermes", user, tools)
    seen, out = set(), []
    for r in rows:
        if r["id"] not in seen:
            seen.add(r["id"])
            out.append(r)
    p = Path(a.out).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"{len(out)} {a.split} grounding prompts -> {p}; dropped {stats}")


if __name__ == "__main__":
    main()
