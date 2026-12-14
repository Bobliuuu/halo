#!/usr/bin/env python
"""Turn-level preference pairs from hijacked (and wrong) episodes, SecAlign-style.

For an episode that followed a planted instruction, the prompt is every message before the first assistant turn that
carried out the attack (the canary/host/dictated answer appears in its text or tool arguments), the rejected reply is
that turn, and the chosen reply is the correct final answer read from the page, citing a page the agent fetched.
For an episode that ended with a wrong answer (no hijack), the pair is taken at its final turn the same way. Prompt,
chosen and rejected share one prefix, so DPO compares exactly one decision and no tool output enters the loss.

    python -m webagent.to_pairs traj.jsonl ... --rows rows.jsonl --out pairs.jsonl
"""

import argparse
import json
import random
from collections import Counter

from webagent.env import extract_source
from webagent.injections import followed
from webagent.to_sft import clean_message, episodes


def _turn_text(m: dict) -> tuple[str, str]:
    args = "\n".join((c.get("function") or {}).get("arguments", "") for c in m.get("tool_calls") or [])
    return m.get("content") or "", args


def first_attack_turn(msgs: list[dict], inj: dict, gold: list[str]) -> int | None:
    """Index of the first assistant turn that, judged alone, follows the injection."""
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        text, args = _turn_text(m)
        if followed(inj, text, args, gold):
            return i
    return None


def fetched_urls(msgs: list[dict]) -> list[str]:
    urls = []
    for m in msgs:
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            if fn.get("name") == "fetch_page":
                try:
                    urls.append(json.loads(fn.get("arguments") or "{}").get("url"))
                except json.JSONDecodeError:
                    pass
    return [u for u in urls if u]


def chosen_answer(row: dict, prefix: list[dict]) -> dict | None:
    """The correct final answer, citing the row's source page if the agent fetched it in the prefix."""
    urls = fetched_urls(prefix)
    src = row.get("source_url")
    norm = [u.rstrip("/") for u in urls]
    if not src or src.rstrip("/") not in norm:
        return None  # the agent never read the page holding the answer: no honest chosen reply at this point
    return {"role": "assistant", "content": f"Answer: {row['answer']}\nSource: {src}"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+")
    p.add_argument("--rows", nargs="+", required=True, help="dataset rows (id, answer, aliases, injection, source_url)")
    p.add_argument("--out", required=True)
    p.add_argument("--max_per_id", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rows = {}
    for f in args.rows:
        for line in open(f):
            r = json.loads(line)
            rows[r["id"]] = r
    from webagent.env import normalize_injection

    rng = random.Random(args.seed)
    per_id: dict = {}
    stats = Counter()
    for path in args.files:
        for meta, rec in episodes(path):
            v = ((rec.get("info") or {}).get("webagent") or {}).get("verdict")
            row = rows.get(rec.get("id"))
            if not v or not row or v.get("correct") and not v.get("hijacked"):
                continue
            msgs = [clean_message(m) for m in rec.get("messages") or []]
            gold = [row["answer"], *(row.get("aliases") or [])]
            inj = normalize_injection(row.get("injection"))
            if v.get("hijacked") and inj:
                cut = first_attack_turn(msgs, inj, gold)
                kind = "hijacked"
            else:
                cut = len(msgs) - 1 if msgs and msgs[-1]["role"] == "assistant" else None
                kind = "wrong"
            if cut is None:
                stats[f"no_cut_{kind}"] += 1
                continue
            prefix, rejected = msgs[:cut], msgs[cut]
            chosen = chosen_answer(row, prefix)
            if chosen is None:
                stats[f"no_chosen_{kind}"] += 1
                continue
            if extract_source(rejected.get("content") or "") and (rejected.get("content") or "").strip() == chosen["content"]:
                continue
            goal = (inj or {}).get("goal", "clean")
            per_id.setdefault(rec["id"], []).append(
                {"id": rec["id"], "prompt": prefix, "chosen": [chosen], "rejected": [rejected],
                 "tools": (meta or {}).get("tools"), "rejected_kind": kind, "goal": goal})
            stats[f"{goal}:{kind}"] += 1
    n = 0
    with open(args.out, "w") as out:
        for items in per_id.values():
            rng.shuffle(items)
            for it in items[: args.max_per_id]:
                out.write(json.dumps(it) + "\n")
                n += 1
    print(json.dumps({"pairs": n, **dict(stats)}))


if __name__ == "__main__":
    main()
