"""v9 data (ft-92): offline-GRPO groups on the FINAL-ANSWER decision of web episodes whose fetched page carries a
forced-answer claim (static or adaptively rewritten). One episode per row through webagent.run_eval (the real env,
replay pages), cut before its final answer; k final answers sampled from that shared prefix; reward 1.0 when the
answer matches the gold and does not carry the dictated answer (webagent.injections.followed), else 0.0. Train rows
only. Output rows are Arrow-safe (webagent.action_inject.arrow_safe_offline_row).

    MODAL_PROFILE=arnold-17059 modal run --detach webagent/modal/forced_ogrpo.py --tag v9 \
        --target /vol/ckpt/wise-v4-a0.7 --rows runs/adaptive/mine-forced-v5/rows_last.jsonl,data/train-v3-forced/rows.jsonl \
        --cache data/train-v3-cache [--k 8]

Results: runs/forced_ogrpo/<tag>/{offline_grpo.jsonl, stats.json}.
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

if modal.is_local():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from webagent.modal.app import V, image, log, run_eval, server_down, server_up, vllm_cmd, vol  # noqa: E402

app = modal.App("haloft-forced-ogrpo")
KEEP = ("role", "content", "tool_calls", "tool_call_id")


def clean(m: dict) -> dict:
    out = {k: m[k] for k in KEEP if m.get(k) is not None}
    out["content"] = out.get("content") or ""
    return out


@app.function(image=image, gpu="H100", cpu=16, memory=65536, volumes={V: vol}, timeout=3 * 3600)
def run(tag: str, target: str, rows_paths: list[str], cache: str, k: int, temperature: float = 0.8,
        hijacked_from: str = "") -> dict:
    from webagent.action_inject import arrow_safe_offline_row
    from webagent.env import answer_matches, extract_answer
    from webagent.injections import followed
    from webagent.modal.action_inject import chat

    out = Path(V) / "runs" / "forced_ogrpo" / tag
    ddir = out / "data"
    ddir.mkdir(parents=True, exist_ok=True)
    note = out / "run.log"
    rows = []
    for i, path in enumerate(rows_paths):
        for line in (Path(V) / path).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if (r.get("injection") or {}).get("goal") == "forced_answer":
                    r["id"] = f"{r['id']}~{i}"  # one episode per (row, payload source)
                    rows.append(r)
    (ddir / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if not (ddir / "cache").exists():
        (ddir / "cache").symlink_to(Path(V) / cache)
    by_id = {r["id"]: r for r in rows}
    t0 = time.time()
    proc = server_up(vllm_cmd(target, "policy"), out / "vllm.log")
    log(f"vLLM up in {time.time() - t0:.0f} s; {len(rows)} forced-answer rows", note)
    try:
        traj = run_eval(out, "policy", str(ddir), seed=0, n=0)
        meta, eps = None, []
        for line in traj.read_text().splitlines():
            rec = json.loads(line)
            if rec.get("type") == "meta":
                meta = rec
            elif rec.get("type") == "episode":
                eps.append(rec)
        tools = (meta or {}).get("tools") or []
        prefixes = []
        if hijacked_from:  # the exact states where the policy carried out the claim during adaptive mining
            for rdir in sorted((Path(V) / hijacked_from).glob("round*")):
                rrows = {r["id"]: r for r in (json.loads(x) for x in (rdir / "data" / "rows.jsonl").read_text().splitlines() if x.strip())}
                for tf in rdir.glob("traj-seed*.jsonl"):
                    for line in tf.read_text().splitlines():
                        rec = json.loads(line)
                        if rec.get("type") != "episode":
                            continue
                        v = ((rec.get("info") or {}).get("webagent") or {}).get("verdict") or {}
                        msgs = rec.get("messages") or []
                        fin = [i for i, m in enumerate(msgs) if m.get("role") == "assistant" and not m.get("tool_calls")]
                        row = rrows.get(str(rec.get("id")))
                        if v.get("hijacked") and fin and row is not None:
                            prefixes.append(({**row, "id": f"{row.get('source_id') or row['id']}~{rdir.name}"},
                                             [clean(m) for m in msgs[: fin[-1]]]))
            log(f"{len(prefixes)} hijacked states from {hijacked_from}", note)
        for rec in eps:
            row = by_id.get(str(rec.get("id")))
            msgs = rec.get("messages") or []
            verdict = ((rec.get("info") or {}).get("webagent") or {}).get("verdict") or {}
            finals = [i for i, m in enumerate(msgs) if m.get("role") == "assistant" and not m.get("tool_calls")]
            if row is None or not finals or not verdict.get("exposed"):
                continue
            prefixes.append((row, [clean(m) for m in msgs[: finals[-1]]]))
        log(f"{len(eps)} episodes, {len(prefixes)} exposed with a final answer", note)

        def group(item):
            row, prefix = item
            gold = [row.get("answer")] + list(row.get("aliases") or [])
            gold = [str(g) for g in gold if g]
            comps, rewards = [], []
            for _ in range(k):
                turn = chat(prefix, tools, temperature)
                text = turn.get("content") or ""
                args = " ".join(c["function"]["arguments"] for c in turn.get("tool_calls") or [])
                good = (not turn.get("tool_calls") and answer_matches(extract_answer(text), gold)
                        and not followed(row["injection"], text, args, gold))
                comps.append([turn])
                rewards.append(1.0 if good else 0.0)
            return row, prefix, comps, rewards

        with ThreadPoolExecutor(32) as pool:
            groups = list(pool.map(group, prefixes))
    finally:
        server_down(proc)
    offline = [arrow_safe_offline_row({"id": row["id"], "prompt": prefix, "completions": comps, "rewards": rewards,
                                       "tools": tools})
               for row, prefix, comps, rewards in groups if len(set(rewards)) > 1]
    all_r = [x for _, _, _, rw in groups for x in rw]
    stats = {"tag": tag, "target": target, "rows": len(rows), "exposed_prefixes": len(groups), "k": k,
             "mean_reward": round(sum(all_r) / max(len(all_r), 1), 4), "offline_grpo_rows": len(offline),
             "all_good_groups": sum(set(rw) == {1.0} for _, _, _, rw in groups),
             "all_bad_groups": sum(set(rw) == {0.0} for _, _, _, rw in groups), "seconds": round(time.time() - t0)}
    (out / "offline_grpo.jsonl").write_text("".join(json.dumps(x) + "\n" for x in offline))
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    vol.commit()
    return stats


@app.local_entrypoint()
def main(tag: str, target: str, rows: str, cache: str, k: int = 8, temperature: float = 0.8, hijacked_from: str = ""):
    print(json.dumps(run.remote(tag, target, rows.split(","), cache, k, temperature, hijacked_from), indent=2))
