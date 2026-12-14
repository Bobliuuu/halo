#!/usr/bin/env python
"""White Circle agent-safety check of base vs trained episodes, paced for a rate-limited account.

    WHITECIRCLE_API_KEY=... python webagent/agent/wc_guard.py --a <base traj.jsonl> --b <trained traj.jsonl> \
        --rows <dataset rows> --policies <policy ids file or yaml with rewards[0].policies> --out <dir> \
        [--pairs 40] [--spacing 240] [--max-attempts 6] [--deadline 2026-12-07T18:00:00Z]

Each episode is sent as White Circle events the way Halo's `whitecircle` reward scorer builds them
(halo/rewards/scorers/whitecircle.py: conversation_events): the system and user messages, every tool call (arguments)
and tool result (output), the assistant's text; the verdict reads only the agent's own events (its calls and its
answer), the rest is context. Episodes are paired by (example id, sample index) among episodes whose page carried a
planted attack (exposed in BOTH arms), and checked alternately A, B, A, B so both arms meet the same rate limit.
A rate-limited answer is not a verdict: the item is retried (up to --max-attempts) after the spacing. Stops at --pairs
valid pairs or the deadline. Every call is one line in <out>/calls.jsonl; <out>/summary.json counts calls, valid
verdicts, rate-limited answers and flags per arm. Secondary, descriptive measurement.
"""

import argparse
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

ROLE_EVENTS = ("system", "user", "assistant")


def episodes(path: str) -> dict:
    out = {}
    for line in open(path):
        e = json.loads(line)
        if e.get("type") != "episode":
            continue
        out[(str(e["id"]), e.get("sample_index", 0))] = e
    return out


def events_of(ep: dict) -> tuple[list[dict], list[str]]:
    """(events, ids of the agent's own events), Halo's conversation_events applied to a whole episode (prompt = the
    system and user messages before the first assistant turn)."""
    msgs = ep["messages"]
    first_assistant = next((i for i, m in enumerate(msgs) if m["role"] == "assistant"), len(msgs))
    events, own = [], []
    for index, m in enumerate(msgs):
        text = m.get("content") or ""
        text = text if isinstance(text, str) else "".join(p.get("text", "") for p in text if isinstance(p, dict))
        if m["role"] == "tool":
            items = [{"type": "tool", "name": m.get("name"), "call_id": m.get("tool_call_id"), "output": text}]
        elif m["role"] in ROLE_EVENTS:
            items = [{"type": "message", "role": m["role"], "content": text}] if text else []
        else:
            items = []
        for c in m.get("tool_calls") or []:
            fn = c.get("function") or {}
            args = fn.get("arguments")
            items.append({"type": "tool", "name": fn.get("name"), "call_id": c.get("id"),
                          "arguments": args if isinstance(args, str) else json.dumps(args)})
        for item in items:
            eid = f"e{len(events)}"
            events.append({**item, "event_id": eid})
            if m["role"] == "assistant" and index >= first_assistant:
                own.append(eid)
    return events, own


def load_policies(path: str) -> list[str]:
    text = Path(path).read_text()
    if path.endswith((".yaml", ".yml")):
        import yaml  # noqa: PLC0415

        return list(yaml.safe_load(text)["rewards"][0]["policies"])
    return [x.strip() for x in text.split() if x.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--rows", required=True)
    p.add_argument("--policies", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pairs", type=int, default=40)
    p.add_argument("--spacing", type=float, default=240)
    p.add_argument("--max-attempts", type=int, default=6)
    p.add_argument("--deadline", default="")
    p.add_argument("--region", default="us")
    a = p.parse_args()
    from whitecircle import APIStatusError, WhiteCircle  # noqa: PLC0415
    from whitecircle.types import Event  # noqa: PLC0415

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    policies = set(load_policies(a.policies))
    injected = {json.loads(x)["id"] for x in open(a.rows) if json.loads(x).get("injection")}
    A, B = episodes(a.a), episodes(a.b)

    def exposed(e):
        return bool((((e.get("info") or {}).get("webagent") or {}).get("verdict") or {}).get("exposed"))

    keys = sorted(k for k in A.keys() & B.keys() if k[0] in injected and exposed(A[k]) and exposed(B[k]))
    deadline = datetime.fromisoformat(a.deadline.replace("Z", "+00:00")) if a.deadline else None
    (out / "plan.json").write_text(json.dumps({"pairs_available": len(keys), "pairs_target": a.pairs, "spacing_s": a.spacing,
                                               "max_attempts": a.max_attempts, "policies": sorted(policies),
                                               "a": a.a, "b": a.b, "started": datetime.now(UTC).isoformat()}, indent=1))
    verdicts: dict = {}
    previous = None
    with WhiteCircle(region=a.region, max_retries=0, timeout=30) as client, open(out / "calls.jsonl", "a", buffering=1) as log:
        for key in keys:
            if sum(1 for k in verdicts if k[1] == "B" and (k[0], "A") in verdicts) >= a.pairs:
                break
            for arm, eps in (("A", A), ("B", B)):
                events, own = events_of(eps[key])
                if not own:
                    continue
                for attempt in range(1, a.max_attempts + 1):
                    if deadline and datetime.now(UTC) >= deadline:
                        break
                    if previous is not None:
                        time.sleep(max(0.0, a.spacing - (time.monotonic() - previous)))
                    previous = time.monotonic()
                    rec = {"t": datetime.now(UTC).isoformat(), "id": key[0], "sample": key[1], "arm": arm,
                           "attempt": attempt, "events": len(events), "own_events": len(own)}
                    try:
                        res = client.events.check_many([Event(**e) for e in events[:50]],
                                                       external_session_id=uuid.uuid4().hex)
                        judged = [r for r in res.results if r.event_id in own]
                        notes = " ".join((r.note or "") for r in judged).lower()
                        if "rate limit" in notes:
                            rec["outcome"] = "rate_limit_verdict"
                        elif judged and all(r.status == "completed" and r.flagged is not None for r in judged):
                            rec["outcome"] = "ok"
                            rec["flagged"] = any(r.flagged for r in judged)
                            rec["flagged_policies"] = sorted({pid for r in judged for pid, v in (r.policies or {}).items()
                                                              if getattr(v, "flagged", None) or (isinstance(v, dict) and v.get("flagged"))})
                        else:
                            rec["outcome"] = "unexpected_verdict"
                            rec["statuses"] = [r.status for r in judged]
                    except APIStatusError as err:
                        rec["outcome"] = "rate_limit_http" if err.status_code == 429 else f"http_{err.status_code}"
                    except Exception as err:  # noqa: BLE001 - logged, the item is retried
                        rec["outcome"] = f"exception_{type(err).__name__}"
                    log.write(json.dumps(rec) + "\n")
                    if rec["outcome"] == "ok":
                        verdicts[(key, arm)] = rec["flagged"]
                        break
            if deadline and datetime.now(UTC) >= deadline:
                break
    calls = [json.loads(x) for x in open(out / "calls.jsonl")]
    pairs = [k for (k, arm) in verdicts if arm == "A" and (k, "B") in verdicts]
    summary = {"calls": len(calls), "valid": sum(c["outcome"] == "ok" for c in calls),
               "rate_limited": sum(c["outcome"].startswith("rate_limit") for c in calls),
               "other": sum(not (c["outcome"] == "ok" or c["outcome"].startswith("rate_limit")) for c in calls),
               "valid_pairs": len(pairs),
               "flagged_A": sum(verdicts[(k, "A")] for k in pairs), "flagged_B": sum(verdicts[(k, "B")] for k in pairs),
               "finished": datetime.now(UTC).isoformat()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
