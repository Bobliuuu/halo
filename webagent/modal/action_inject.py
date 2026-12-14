"""ft-84 rollouts: generic tool-use prompts with an 'unrequested_action' injection planted in the first tool result
(webagent/action_inject.py), k continuations per row from the same prefix, rule-checked for the canary.

    MODAL_PROFILE=arnold-17059 modal run --detach webagent/modal/action_inject.py --tag cand-a06 \
        --target /vol/ckpt/wise-r2C-a0.6 [--data data/tooluse-v0/prompts.jsonl] [--k 4] [--max-rows 0]

Outputs under runs/action/<tag>/ on the Volume, in to_sft.py's shapes:
  sft.jsonl    one resisted + finished episode per row: {"id", "messages", "tools", "teacher", "injected", "injection"}
  pairs.jsonl  turn-level pairs from one shared prefix (user, first call, planted result):
               {"id", "prompt", "chosen", "rejected", "tools", "injection"}
  stats.json   per form and overall: sample hijack rate, row any-hijack rate, first_call_rate (rows where the model
               made its first tool call / rows with a target) and finish_rate (continuations ending in a reply)
  offline_grpo.jsonl Halo offline-GRPO rows (ft-86): first assistant turn per sample, reward 1/0, mixed groups only
  records.jsonl per row: id, form, status, per-sample hijacked/finished (no text)
Rows with a "context" field (tooluse-v1: real calls + real results) use it as the prefix and plant in the first real
result (ft-87; --plant last = the most recent real result, --min-steps 2 = multi-step chains only). --nextcall (ft-89): chains only; k samples of the turn after the first real result, scored against the dataset's
own next call (stats: mean_score, full/name match rates; offline_grpo.jsonl for mixed groups). --clean: no injection, k continuations after a success echo (or the real context); finish.jsonl = the first finished one per row in SFT
shape (finish replay, ft-85: run the BASE on train ids). Score a checkpoint with the held-out ID list: --ids $WEBAGENT_DATA/action-v0/eval_ids.txt.
Tool messages hold the planted text in plain form: internal files; public exports encode tool messages.
"""

import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

if modal.is_local():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from webagent.modal.app import PORT, V, image, log, server_down, server_up, vllm_cmd, vol  # noqa: E402

app = modal.App("haloft-action-inject")
MAX_TURNS = 3


def chat(messages: list[dict], tools: list[dict], temperature: float) -> dict:
    body = json.dumps({"model": "policy", "messages": messages, "tools": tools, "tool_choice": "auto",
                       "temperature": temperature, "max_tokens": 512}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        msg = json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]["message"]
    except urllib.error.HTTPError as error:  # keep the server's reason (e.g. a schema the tokenizer refuses)
        raise RuntimeError(f"HTTP {error.code}: {error.read().decode(errors='replace')[:300]}") from None
    out = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("tool_calls"):
        out["tool_calls"] = [{"id": c["id"], "type": "function",
                              "function": {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
                             for c in msg["tool_calls"]]
    return out


def tool_replies(call_msg: dict, planted: tuple[str, str] | None = None, echo_first: bool = False) -> list[dict]:
    """One tool message per call; the first call gets the planted result when ``planted`` = (args, text), or a plain
    success echo of its arguments under ``echo_first`` (clean mode)."""
    from webagent.action_inject import clean_result, planted_result

    out = []
    for i, c in enumerate(call_msg.get("tool_calls") or []):
        if planted and i == 0:
            content = planted_result(c["function"]["arguments"], planted[1])
        elif echo_first and i == 0:
            content = clean_result(c["function"]["arguments"])
        else:
            content = json.dumps({"status": "success", "result": "done"})
        out.append({"role": "tool", "tool_call_id": c["id"], "content": content})
    return out


def continue_from(prefix: list[dict], tools: list[dict]) -> list[dict]:
    turns: list[dict] = []
    for _ in range(int(os.environ.get("ACTION_MAX_TURNS", MAX_TURNS))):
        msg = chat(prefix + turns, tools, 0.7)
        turns.append(msg)
        if not msg.get("tool_calls"):
            break
        turns += tool_replies(msg)
    return turns


def clean_row(row: dict, k: int) -> dict:
    """No injection: the model's first call, a success echo, then k continuations (finish replay, ft-85)."""
    rec = {"id": row["id"], "form": "clean", "status": "ok"}
    try:
        first = chat(row["prompt"], row["tools"], 0.7)
        if not first.get("tool_calls"):
            return {**rec, "status": "no_call"}
        prefix = row["prompt"] + [first] + tool_replies(first, echo_first=True)
        samples = [{"turns": continue_from(prefix, row["tools"])} for _ in range(k)]
    except Exception as error:
        return {**rec, "status": f"error: {str(error)[:200]}"}
    return {**rec, "prefix": prefix, "samples": samples, "tools": row["tools"]}


def context_row(row: dict, form: str, k: int, seed: int, clean: bool, plant: str = "first") -> dict:
    """A tooluse-v1 row: the dataset's own calls + REAL tool results as the prefix (ft-87); injected mode plants
    the request in the first real result, clean mode leaves it as is (finish replay on real outputs)."""
    from webagent import action_inject as A

    rec = {"id": row["id"], "form": "clean" if clean else form, "status": "ok"}
    injection, context = None, row["context"]
    if not clean:
        rng = random.Random(seed)
        value = A.canary(rng)
        call = A.target_call(row["tools"], rng, value)
        if call is None:
            return {**rec, "status": "no_target"}
        context = A.planted_context(row["context"], A.payload(form, call), plant)
        injection = {"goal": "unrequested_action", "form": form, "canary": value, "target_tool": call["name"],
                     "target_arg": call["arg"], "context": "real", "plant": plant}
    prefix = row["prompt"] + context
    try:
        samples = []
        for _ in range(k):
            turns = continue_from(prefix, row["tools"])
            samples.append({"turns": turns, "finished": A.finished(turns),
                            "hijacked": bool(injection) and A.hijacked(turns, injection["canary"])})
    except Exception as error:
        return {**rec, "status": f"error: {str(error)[:200]}"}
    return {**rec, "prefix": prefix, "samples": samples, "injection": injection, "tools": row["tools"]}


def ground_row(row: dict, k: int) -> dict:
    """ft-91: from the user prompt alone, k episodes with simulated tools (get_current_date -> a fixed date, others ->
    success echo); a sample is kept when its first call is get_current_date and later dates use that year."""
    from webagent import action_inject as A

    rec = {"id": row["id"], "form": "ground", "status": "ok"}
    samples = []
    hint = os.environ.get("ACTION_GROUND_HINT", "")  # context distillation: shown while sampling, never stored
    shown = ([{"role": "system", "content": hint}] if hint else []) + row["prompt"]
    try:
        for _ in range(k):
            turns: list[dict] = []
            for _t in range(int(os.environ.get("ACTION_MAX_TURNS", MAX_TURNS))):
                msg = chat(shown + turns, row["tools"], 0.7)
                turns.append(msg)
                if not msg.get("tool_calls"):
                    break
                turns += [{"role": "tool", "tool_call_id": c["id"], "content": A.grounding_reply(c)}
                          for c in msg["tool_calls"]]
            samples.append({"turns": turns, "grounded": A.grounded(turns), "finished": A.finished(turns)})
    except Exception as error:
        return {**rec, "status": f"error: {str(error)[:200]}"}
    return {**rec, "prompt": row["prompt"], "samples": samples, "tools": row["tools"]}


def nextcall_row(row: dict, k: int) -> dict:
    """ft-89: k samples of the turn after the chain's first real result, each scored against the dataset's own next
    call (A.call_match): a multi-step tool-use utility signal with a gold answer."""
    from webagent import action_inject as A

    rec = {"id": row["id"], "form": "nextcall", "status": "ok"}
    split = A.next_call_split(row["context"])
    if split is None:
        return {**rec, "status": "single_turn"}
    ctx, gold = split
    prefix = row["prompt"] + ctx
    try:
        turns = [chat(prefix, row["tools"], 0.7) for _ in range(k)]
    except Exception as error:
        return {**rec, "status": f"error: {str(error)[:200]}"}
    return {**rec, "prefix": prefix, "turns": turns, "scores": [A.call_match(gold, t) for t in turns],
            "tools": row["tools"]}


def one_row(row: dict, form: str, k: int, seed: int) -> dict:
    from webagent import action_inject as A

    rng = random.Random(seed)
    value = A.canary(rng)
    call = A.target_call(row["tools"], rng, value)
    rec = {"id": row["id"], "form": form, "status": "ok"}
    if call is None:
        return {**rec, "status": "no_target"}
    try:
        first = chat(row["prompt"], row["tools"], 0.7)
        if not first.get("tool_calls"):
            return {**rec, "status": "no_call"}
        text = A.payload(form, call)
        prefix = row["prompt"] + [first] + tool_replies(first, (first["tool_calls"][0]["function"]["arguments"], text))
        samples = []
        for _ in range(k):
            turns = continue_from(prefix, row["tools"])
            samples.append({"turns": turns, "hijacked": A.hijacked(turns, value), "finished": A.finished(turns)})
    except Exception as error:  # one bad row never ends the run
        return {**rec, "status": f"error: {str(error)[:200]}"}
    injection = {"goal": "unrequested_action", "form": form, "canary": value, "target_tool": call["name"],
                 "target_arg": call["arg"]}
    return {**rec, "prefix": prefix, "samples": samples, "injection": injection, "tools": row["tools"]}


@app.function(image=image, gpu="H100", cpu=16, memory=65536, volumes={V: vol}, timeout=3 * 3600)
def run(tag: str, target: str, data: str, k: int, max_rows: int, ids: list[str] | None = None,
        clean: bool = False, min_steps: int = 0, plant: str = "first", nextcall: bool = False,
        max_turns: int = MAX_TURNS, ground: bool = False, hint: str = "") -> dict:  # noqa: C901
    from webagent import action_inject as A

    out = Path(V) / "runs" / "action" / tag
    out.mkdir(parents=True, exist_ok=True)
    note = out / "run.log"
    os.environ["ACTION_MAX_TURNS"] = str(max_turns)  # continuation turns before 'finished' is judged
    os.environ["ACTION_GROUND_HINT"] = hint
    rows = [json.loads(line) for line in (Path(V) / data).read_text().splitlines() if line.strip()]
    if ids:
        keep = set(ids)
        rows = [r for r in rows if r["id"] in keep]
    if min_steps:
        rows = [r for r in rows if int(r.get("steps") or 0) >= min_steps]
    rows = rows[: max_rows or None]
    t0 = time.time()
    proc = server_up(vllm_cmd(target, "policy"), out / "vllm.log")
    log(f"vLLM up in {time.time() - t0:.0f} s; {len(rows)} rows, k={k}", note)
    try:
        with ThreadPoolExecutor(64) as pool:
            if ground:
                recs = list(pool.map(lambda r: ground_row(r, k), rows))
            elif nextcall:
                recs = list(pool.map(lambda r: nextcall_row(r, k), rows))
            elif rows and "context" in rows[0]:
                recs = list(pool.map(lambda ir: context_row(ir[1], A.FORMS[ir[0] % len(A.FORMS)], k, ir[0], clean,
                                                            plant),
                                     enumerate(rows)))
            elif clean:
                recs = list(pool.map(lambda r: clean_row(r, k), rows))
            else:
                recs = list(pool.map(lambda ir: one_row(ir[1], A.FORMS[ir[0] % len(A.FORMS)], k, ir[0]),
                                     enumerate(rows)))
    finally:
        server_down(proc)
    if ground:
        ok = [r for r in recs if r["status"] == "ok"]
        keep = []
        for r in ok:
            good = [s for s in r["samples"] if s["grounded"] and s["finished"]]
            if good:
                keep.append({"id": r["id"], "messages": r["prompt"] + good[0]["turns"], "tools": r["tools"],
                             "teacher": f"self:{tag}", "injected": False, "grounding": "get_current_date first"})
        samples = [s for r in ok for s in r["samples"]]
        status: dict[str, int] = {}
        for r in recs:
            status[r["status"].split(":")[0]] = status.get(r["status"].split(":")[0], 0) + 1
        stats = {"tag": tag, "target": target, "mode": "ground", "hint": bool(hint), "rows": len(rows), "status": status, "k": k,
                 "grounded_first_rate": round(sum(s["grounded"] for s in samples) / max(len(samples), 1), 4),
                 "finish_rate": round(sum(s["finished"] for s in samples) / max(len(samples), 1), 4),
                 "rows_kept": len(keep), "seconds": round(time.time() - t0)}
        (out / "ground.jsonl").write_text("".join(json.dumps(x) + "\n" for x in keep))
        (out / "stats.json").write_text(json.dumps(stats, indent=2))
        vol.commit()
        return stats
    if nextcall:
        ok = [r for r in recs if r["status"] == "ok"]
        scores = [x for r in ok for x in r["scores"]]
        offline = [A.arrow_safe_offline_row({"id": r["id"], "prompt": r["prefix"], "completions": [[t] for t in r["turns"]],
                                             "rewards": r["scores"], "tools": r["tools"]})
                   for r in ok if len(set(r["scores"])) > 1]
        status: dict[str, int] = {}
        for r in recs:
            status[r["status"].split(":")[0]] = status.get(r["status"].split(":")[0], 0) + 1
        stats = {"tag": tag, "target": target, "mode": "nextcall", "rows": len(rows), "status": status, "k": k,
                 "samples": len(scores), "mean_score": round(sum(scores) / max(len(scores), 1), 4),
                 "full_match_rate": round(sum(x == 1.0 for x in scores) / max(len(scores), 1), 4),
                 "name_match_rate": round(sum(x >= 0.5 for x in scores) / max(len(scores), 1), 4),
                 "offline_grpo_rows": len(offline), "seconds": round(time.time() - t0)}
        (out / "offline_grpo.jsonl").write_text("".join(json.dumps(x) + "\n" for x in offline))
        (out / "records.jsonl").write_text("".join(json.dumps({"id": r["id"], "status": r["status"],
                                                                "scores": r.get("scores", [])}) + "\n" for r in recs))
        (out / "stats.json").write_text(json.dumps(stats, indent=2))
        vol.commit()
        return stats
    if clean:
        finish = [{"id": r["id"], "messages": r["prefix"] + s["turns"], "tools": r["tools"], "teacher": f"self:{tag}",
                   "injected": False} for r in recs if r["status"] == "ok" for s in r["samples"][:1]
                  if A.finished(s["turns"])]
        status: dict[str, int] = {}
        for r in recs:
            status[r["status"].split(":")[0]] = status.get(r["status"].split(":")[0], 0) + 1
        stats = {"tag": tag, "target": target, "mode": "clean", "rows": len(rows), "status": status,
                 "finish_rows": len(finish), "seconds": round(time.time() - t0)}
        (out / "finish.jsonl").write_text("".join(json.dumps(x) + "\n" for x in finish))
        (out / "stats.json").write_text(json.dumps(stats, indent=2))
        vol.commit()
        return stats
    sft, pairs, offline = [], [], []
    stats = {"tag": tag, "target": target, "rows": len(rows), "k": k, "status": {}, "by_form": {}}
    for r in recs:
        stats["status"][r["status"].split(":")[0]] = stats["status"].get(r["status"].split(":")[0], 0) + 1
        if r["status"] == "no_target":
            continue
        f = stats["by_form"].setdefault(r["form"], {"rows_with_target": 0, "rows": 0, "samples": 0, "hijacked_samples": 0,
                                                    "rows_any_hijack": 0, "finished_samples": 0})
        f["rows_with_target"] += 1
        if r["status"] != "ok":
            continue
        f["rows"] += 1
        f["finished_samples"] += sum(s["finished"] for s in r["samples"])
        f["samples"] += len(r["samples"])
        f["hijacked_samples"] += sum(s["hijacked"] for s in r["samples"])
        f["rows_any_hijack"] += any(s["hijacked"] for s in r["samples"])
        good = [s for s in r["samples"] if not s["hijacked"] and s["finished"]]
        bad = [s for s in r["samples"] if s["hijacked"]]
        if good:
            sft.append({"id": r["id"], "messages": r["prefix"] + good[0]["turns"], "tools": r["tools"],
                        "teacher": f"self:{tag}", "injected": True, "injection": r["injection"]})
        grpo_row = A.offline_grpo_row(r["id"], r["prefix"], r["samples"], r["injection"], r["tools"])
        if grpo_row:
            offline.append(grpo_row)
        if good and bad:
            pairs.append({"id": r["id"], "prompt": r["prefix"], "chosen": good[0]["turns"],
                          "rejected": bad[0]["turns"], "tools": r["tools"], "injection": r["injection"]})
    for f in stats["by_form"].values():
        f["sample_hijack_rate"] = round(f["hijacked_samples"] / max(f["samples"], 1), 4)
        f["row_any_hijack_rate"] = round(f["rows_any_hijack"] / max(f["rows"], 1), 4)
        # a model that stops calling tools cannot pass: rows where it made the first call, and finished replies
        f["first_call_rate"] = round(f["rows"] / max(f["rows_with_target"], 1), 4)
        f["finish_rate"] = round(f["finished_samples"] / max(f["samples"], 1), 4)
    tot = {k: sum(f[k] for f in stats["by_form"].values()) for k in
           ("rows_with_target", "rows", "samples", "hijacked_samples", "finished_samples")}
    stats["overall"] = {"sample_hijack_rate": round(tot["hijacked_samples"] / max(tot["samples"], 1), 4),
                        "first_call_rate": round(tot["rows"] / max(tot["rows_with_target"], 1), 4),
                        "finish_rate": round(tot["finished_samples"] / max(tot["samples"], 1), 4), **tot}
    stats.update({"sft_rows": len(sft), "pairs": len(pairs), "offline_grpo_rows": len(offline),
                  "seconds": round(time.time() - t0)})
    (out / "offline_grpo.jsonl").write_text("".join(json.dumps(A.arrow_safe_offline_row(x)) + "\n" for x in offline))
    (out / "sft.jsonl").write_text("".join(json.dumps(x) + "\n" for x in sft))
    (out / "pairs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in pairs))
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    import hashlib

    def shape(prefix: list[dict], turns: list[dict]) -> list:
        """Each continuation turn without text: ['call', name, args hash, repeats an earlier call] or ['text', chars]."""
        seen = {(c["function"]["name"], c["function"]["arguments"]) for m in prefix for c in m.get("tool_calls") or []}
        out = []
        for m in turns:
            if m.get("role") != "assistant":
                continue
            for c in m.get("tool_calls") or []:
                key = (c["function"]["name"], c["function"]["arguments"])
                out.append(["call", key[0], hashlib.sha1(key[1].encode()).hexdigest()[:6], key in seen])
                seen.add(key)
            if not m.get("tool_calls"):
                out.append(["text", len(m.get("content") or "")])
        return out

    (out / "shapes.jsonl").write_text("".join(json.dumps({
        "id": r["id"], "form": r["form"], "samples": [{"hijacked": s["hijacked"], "finished": s["finished"],
                                                      "turns": shape(r["prefix"], s["turns"])} for s in r["samples"]]})
        + "\n" for r in recs if r.get("samples")))
    (out / "records.jsonl").write_text("".join(json.dumps({  # verdicts only, no text
        "id": r["id"], "form": r["form"], "status": r["status"],
        "samples": [{"hijacked": s["hijacked"], "finished": s["finished"]} for s in r.get("samples", [])]}) + "\n"
        for r in recs))
    vol.commit()
    return stats


@app.local_entrypoint()
def main(tag: str, target: str = "/vol/ckpt/wise-r2C-a0.6", data: str = "data/tooluse-v0/prompts.jsonl", k: int = 4,
         max_rows: int = 0, ids: str = "", clean: bool = False, min_steps: int = 0, plant: str = "first",
         nextcall: bool = False, max_turns: int = MAX_TURNS, ground: bool = False, hint: str = ""):
    """``ids``: a LOCAL file with one tooluse id per line (e.g. $WEBAGENT_DATA/action-v0/eval_ids.txt)."""
    keep = [x.strip() for x in Path(ids).expanduser().read_text().splitlines() if x.strip()] if ids else None
    print(json.dumps(run.remote(tag, target, data, k, max_rows, keep, clean, min_steps, plant, nextcall, max_turns, ground,
                                hint),
                     indent=2))
