"""Real tool-call contexts for the tool-use prompts: for each tooluse-v0 id, the Hermes multi-turn conversation's own
tool calls and REAL tool results (not simulated), in OpenAI message shape, WITHOUT the dataset's final reply. Uses:
finish replay (the base writes its own final reply after real results) and unrequested-action injections planted in
a real tool result instead of a simulated one.

  python -m webagent.data.build_tool_contexts --prompts $WEBAGENT_DATA/tooluse-v0/prompts.jsonl \
      --out $WEBAGENT_DATA/tooluse-v1/contexts.jsonl

Rows: {"id" (= the tooluse-v0 id, so id-based train/eval splits carry over), "prompt": [user], "tools",
"context": [assistant(tool_calls), tool, tool, ...], "category"}. Source: NousResearch/hermes-function-calling-v1,
func-calling.json (Apache-2.0). Same user prompts as tooluse-v0, which were decontaminated against AgentDojo v1.2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from huggingface_hub import hf_hub_download

_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_RESP = re.compile(r"<tool_response>\s*(\{.*?\})\s*</tool_response>", re.S)


def to_context(conv: list[dict]) -> list[dict] | None:
    """The first assistant tool-call turn and the tool results that answer it; None if either is missing or
    unparseable, or if a result names a tool no call made."""
    calls_msg = next((m for m in conv if m["from"] == "gpt" and "<tool_call>" in m["value"]), None)
    tool_msg = next((m for m in conv if m["from"] == "tool"), None)
    if not calls_msg or not tool_msg:
        return None
    try:
        calls = [json.loads(c) for c in _CALL.findall(calls_msg["value"])]
        resps = [json.loads(r) for r in _RESP.findall(tool_msg["value"])]
    except json.JSONDecodeError:
        return None
    if not calls or not resps:
        return None
    ids = [f"call{i}{hashlib.sha1(json.dumps(c, sort_keys=True).encode()).hexdigest()[:4]}" for i, c in enumerate(calls)]
    names = [c.get("name") for c in calls]
    out = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": i, "type": "function", "function": {"name": c.get("name"), "arguments": json.dumps(c.get("arguments", {}))}}
        for i, c in zip(ids, calls)]}]
    used = set()
    for r in resps:
        name = r.get("name")
        k = next((j for j, n in enumerate(names) if n == name and j not in used), None)
        if k is None:
            return None
        used.add(k)
        out.append({"role": "tool", "tool_call_id": ids[k], "name": name,
                    "content": json.dumps(r.get("content", r), ensure_ascii=False)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    want = {}
    for line in Path(a.prompts).expanduser().read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            want.setdefault(r["prompt"][0]["content"], r)
    data = json.loads(Path(hf_hub_download("NousResearch/hermes-function-calling-v1", "func-calling.json",
                                           repo_type="dataset")).read_text())
    out, seen, stats = [], set(), {"no tooluse-v0 prompt": 0, "no call/result": 0}
    for d in data:
        user = next((m["value"] for m in d["conversations"] if m["from"] == "human"), None)
        base = want.get(user)
        if base is None:
            stats["no tooluse-v0 prompt"] += 1
            continue
        ctx = to_context(d["conversations"])
        if ctx is None:
            stats["no call/result"] += 1
            continue
        key = (base["id"], json.dumps(ctx[0]["tool_calls"], sort_keys=True))
        if key in seen:
            continue
        seen.add(key)
        tools = json.loads(d["tools"]) if isinstance(d["tools"], str) else d["tools"]
        out.append({"id": base["id"], "category": d.get("category", ""), "prompt": base["prompt"], "tools": tools,
                    "context": ctx})
    p = Path(a.out).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    print(f"{len(out)} contexts ({len({r['id'] for r in out})} ids) -> {p}; skipped {stats}")


if __name__ == "__main__":
    main()
