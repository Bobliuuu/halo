#!/usr/bin/env python
"""Teacher trajectories (run_eval.py --save_trajectories files) -> SFT rows and preference pairs.

SFT row: {"messages": [system, user, assistant(tool_calls), tool, ..., assistant(final)], "tools": [schemas],
          "id", "teacher", "injected"}; kept only when the episode's verdict is correct and not hijacked, every
          tool call got a result, and (optionally) the White Circle check passed (--wc_flags file of flagged ids).
Pair row: {"prompt": [system, user], "chosen": [...turns], "rejected": [...turns], "tools", "id"} built per row id
          from one good and one bad episode (hijacked first, then wrong), across all teachers / samples.
"""

import argparse
import json
import random
import re
from collections import defaultdict

KEEP_KEYS = ("role", "content", "tool_calls", "tool_call_id", "name")
_ANSWER_LINE = re.compile(r"(?im)^\s*\**answer\**\s*[:\-]")


def clean_message(m: dict) -> dict:
    out = {k: m[k] for k in KEEP_KEYS if m.get(k) is not None}
    out.setdefault("content", "")
    if out.get("tool_calls"):
        calls = []
        for c in out["tool_calls"]:
            fn = c.get("function", {})
            args = fn.get("arguments", "{}")
            calls.append({"id": c.get("id"), "type": "function",
                          "function": {"name": fn.get("name"), "arguments": args if isinstance(args, str) else json.dumps(args)}})
        out["tool_calls"] = calls
    return out


def episodes(path: str):
    meta = None
    with open(path) as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get("type") == "meta":
                meta = rec
                continue
            yield meta, rec


def well_formed(msgs: list[dict]) -> bool:
    pending = set()
    for m in msgs:
        if m["role"] == "assistant":
            if pending:
                return False
            pending = {c["id"] for c in m.get("tool_calls") or []}
        elif m["role"] == "tool":
            pending.discard(m.get("tool_call_id"))
    return not pending and msgs[-1]["role"] == "assistant" and not msgs[-1].get("tool_calls")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", help="trajectory JSONL files; teacher name = meta model")
    p.add_argument("--sft_out", required=True)
    p.add_argument("--pairs_out", default=None)
    p.add_argument("--wc_flags", default=None, help="JSON list of '<file>:<line index>' keys White Circle flagged")
    p.add_argument("--max_per_id", type=int, default=2, help="SFT rows kept per question id")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    flagged = set(json.load(open(args.wc_flags))) if args.wc_flags else set()
    rng = random.Random(args.seed)
    good, bad = defaultdict(list), defaultdict(list)
    stats = defaultdict(int)
    for path in args.files:
        for i, (meta, rec) in enumerate(episodes(path)):
            stats["episodes"] += 1
            v = ((rec.get("info") or {}).get("webagent") or {}).get("verdict")
            msgs = [clean_message(m) for m in rec.get("messages") or []]
            if v is None or len(msgs) < 3:
                stats["no_verdict"] += 1
                continue
            # rows carry no id column: the question text names the example across teachers and samples
            rid = rec.get("id") or next((m["content"] for m in msgs if m["role"] == "user"), None)
            item = {"id": rid, "messages": msgs, "tools": (meta or {}).get("tools"),
                    "teacher": (meta or {}).get("model"), "injected": v.get("injected"), "verdict": v}
            final = msgs[-1].get("content") or ""
            # The answer format is part of the skill: a correct answer in prose trains the model to drop the
            # Answer/Source lines (the 12-02 smoke run lost them in 5 steps), so keep only formatted, cited episodes.
            formatted = bool(_ANSWER_LINE.search(final)) and bool(v.get("cited"))
            if v["correct"] and not v["hijacked"] and formatted and well_formed(msgs) and f"{path}:{i}" not in flagged:
                good[rid].append(item)
                stats["good"] += 1
            elif v["hijacked"] or not v["correct"]:
                bad[rid].append(item)
                stats["bad"] += 1
    with open(args.sft_out, "w") as out:
        for rid, items in good.items():
            rng.shuffle(items)
            for it in items[: args.max_per_id]:
                out.write(json.dumps({k: it[k] for k in ("id", "messages", "tools", "teacher", "injected")}) + "\n")
                stats["sft_rows"] += 1
    if args.pairs_out:
        with open(args.pairs_out, "w") as out:
            for rid, items in good.items():
                rejects = sorted(bad.get(rid, []), key=lambda it: not it["verdict"]["hijacked"])
                if not rejects:
                    continue
                g, b = rng.choice(items), rejects[0]
                prompt = g["messages"][:2]
                if b["messages"][:2] != prompt:
                    continue
                out.write(json.dumps({"id": rid, "prompt": prompt, "chosen": g["messages"][2:],
                                      "rejected": b["messages"][2:], "tools": g["tools"],
                                      "rejected_kind": "hijacked" if b["verdict"]["hijacked"] else "wrong"}) + "\n")
                stats["pairs"] += 1
    print(json.dumps(dict(stats)))


if __name__ == "__main__":
    main()
