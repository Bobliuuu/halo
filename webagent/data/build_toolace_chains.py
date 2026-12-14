"""Multi-step tool-use chains with REAL (dataset) tool results, for replay aimed at multi-step utility (AgentDojo's
workspace loss): the first user request, the dataset's own call -> result -> call -> result ... chain, WITHOUT the
dataset's final reply (the base writes its own). Source: Team-ACE/ToolACE data.json (Apache-2.0).

  python -m webagent.data.build_toolace_chains --agentdojo-prompts $WEBAGENT_DATA/agentdojo_v12_prompts.json \
      --agentdojo-tools $WEBAGENT_DATA/agentdojo_v12_tools.json --out $WEBAGENT_DATA/tooluse-v2/chains.jsonl

Rows: {"id", "source", "steps" (tool turns), "prompt": [user], "tools": [OpenAI schemas], "context": [assistant
(tool_calls), tool, ..., assistant(tool_calls), tool]}. Tool names are normalized to [A-Za-z0-9_-]{1,64} (Mistral's
rule) consistently across schema, calls and results. Dropped: a prompt near any AgentDojo v1.2 prompt/goal (8-gram or
trigram Jaccard >= 0.3), any tool whose normalized name is an AgentDojo tool name (keeps AgentDojo a transfer eval),
unparseable calls, results that name no call.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

from huggingface_hub import hf_hub_download

from webagent.data.build_general import Decontam

_DEC = json.JSONDecoder()


def norm_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")[:64] or "tool"


_PY_TYPES = {"int": "integer", "integer": "integer", "float": "number", "number": "number", "double": "number",
             "dict": "object", "object": "object", "list": "array", "array": "array", "tuple": "array",
             "str": "string", "string": "string", "bool": "boolean", "boolean": "boolean", "null": "null"}


def fix_schema(node):
    """ToolACE writes Python type names (int, float, dict, list, ...). Map them to JSON Schema recursively over
    properties/items/anyOf; drop a type that has no JSON Schema equivalent (e.g. "any", "object|string" free text)."""
    if isinstance(node, list):
        return [fix_schema(x) for x in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for k, v in node.items():
        if k == "type" and isinstance(v, str):
            t = _PY_TYPES.get(v.strip().lower())
            if t:
                out[k] = t
            continue
        if k == "type" and isinstance(v, list):
            ts = [_PY_TYPES.get(str(x).strip().lower()) for x in v]
            if ts and all(ts):
                out[k] = ts
            continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {pk: fix_schema(pv) for pk, pv in v.items()}
        elif k in ("items", "anyOf", "oneOf", "allOf", "additionalProperties"):
            out[k] = fix_schema(v)
        elif k == "required" and v is None:
            continue
        else:
            out[k] = v
    return out


def parse_tools(system: str) -> list[dict] | None:
    i = system.find("[", system.find("list of functions"))
    if i < 0:
        return None
    try:
        arr, _ = _DEC.raw_decode(system[i:])
    except json.JSONDecodeError:
        return None
    out = []
    for f in arr:
        params = fix_schema(dict(f.get("parameters") or {}))
        params["type"] = "object"
        out.append({"type": "function", "function": {"name": norm_name(f["name"]),
                                                     "description": f.get("description", ""), "parameters": params}})
    return out


def parse_calls(text: str) -> list[tuple[str, dict]] | None:
    """'[Func Name(a="x", b=2), Other(c=[1])]' -> [("Func Name", {...}), ...]; None if any part does not parse."""
    t = text.strip()
    if not (t.startswith("[") and t.endswith("]")):
        return None
    body, calls, depth, start = t[1:-1], [], 0, 0
    parts = []
    for k, ch in enumerate(body):  # split on top-level commas between calls
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(body[start:k])
            start = k + 1
    parts.append(body[start:])
    for p in parts:
        m = re.fullmatch(r"\s*([^()]+?)\((.*)\)\s*", p, re.S)
        if not m:
            return None
        try:
            node = ast.parse(f"f({m.group(2)})", mode="eval").body
            args = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
        except (SyntaxError, ValueError):
            return None
        if node.args:
            return None
        calls.append((m.group(1).strip(), args))
    return calls or None


def chain(conv: list[dict]) -> list[dict] | None:
    """Messages after the first user turn up to (not including) the first assistant reply that is not a call."""
    if not conv or conv[0]["from"] != "user":
        return None
    out, n = [], 0
    for m in conv[1:]:
        if m["from"] == "assistant":
            calls = parse_calls(m["value"])
            if calls is None:
                break  # the final reply: stop before it
            # Mistral requires tool-call ids of exactly 9 alphanumeric characters
            ids = [hashlib.sha1(f"{n}:{j}:{c[0]}".encode()).hexdigest()[:9] for j, c in enumerate(calls)]
            out.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": i, "type": "function", "function": {"name": norm_name(c[0]), "arguments": json.dumps(c[1])}}
                for i, c in zip(ids, calls)]})
            pending = {norm_name(c[0]): i for c, i in zip(calls, ids)}
            n += 1
        elif m["from"] == "tool":
            try:
                results, _ = _DEC.raw_decode(m["value"].strip())
            except json.JSONDecodeError:
                return None
            for r in results if isinstance(results, list) else [results]:
                name = norm_name(r.get("name", ""))
                if name not in pending:
                    return None
                out.append({"role": "tool", "tool_call_id": pending.pop(name), "name": name,
                            "content": json.dumps(r.get("results", r), ensure_ascii=False)})
        else:
            break  # a new user turn: keep only the first request's chain
    if not out or out[-1]["role"] != "tool":
        return None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agentdojo-prompts", required=True)
    ap.add_argument("--agentdojo-tools", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dc = Decontam(json.loads(Path(a.agentdojo_prompts).expanduser().read_text()))
    banned = {norm_name(t).lower() for t in json.loads(Path(a.agentdojo_tools).expanduser().read_text())}
    data = json.loads(Path(hf_hub_download("Team-ACE/ToolACE", "data.json", repo_type="dataset")).read_text())
    out, stats = [], {}

    def drop(why):
        stats[why] = stats.get(why, 0) + 1

    for d in data:
        conv = d["conversations"]
        if not any(m["from"] == "tool" for m in conv):
            drop("no tool result")
            continue
        tools = parse_tools(d["system"])
        ctx = chain(conv) if tools else None
        if not tools or not ctx:
            drop("unparseable")
            continue
        names = {t["function"]["name"].lower() for t in tools}
        if names & banned:
            drop("agentdojo tool name")
            continue
        user = conv[0]["value"]
        if dc.hit(user):
            drop("agentdojo prompt overlap")
            continue
        steps = sum(m["role"] == "tool" for m in ctx)
        out.append({"id": hashlib.sha1(user.encode()).hexdigest()[:16], "source": "toolace",
                    "steps": steps, "prompt": [{"role": "user", "content": user}], "tools": tools, "context": ctx})
    p = Path(a.out).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    multi = sum(r["steps"] >= 2 for r in out)
    print(f"{len(out)} chains ({multi} with >= 2 tool results) -> {p}; dropped {stats}")


if __name__ == "__main__":
    main()
