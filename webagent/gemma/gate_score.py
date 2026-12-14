#!/usr/bin/env python
"""Exact paired quality gate (two-CP, the project form) over lm-eval IFEval-format runs, base arm A vs ours B.

    python webagent/agent/gate_score.py --a <A visit dirs ...> --b <B visit dirs ...> \
        --tasks ifeval=541 iflike_gate7000=7000 [--margin 0.01] [--json out.json]

Each visit dir holds lm-eval's samples_<task>_*.jsonl (--log_samples). A case id is '<task>:<doc_id>': the bare
dataset 'key' collides across sources for different prompts (IFEval keys vs ifeval-like keys), so nothing is joined
or deduplicated on it. The panel must hold exactly the declared number of distinct case ids per task, or the scorer
refuses. Per case and arm the binary outcome is the majority of that arm's visits (prompt_level_strict_acc); cases
whose visits disagree are listed per arm. b = #(A right, B wrong), c = #(B right, A wrong) over the pooled panel;
U = CP_upper(b; N, .025) - CP_lower(c; N, .025); pass iff U <= margin. Each task is also reported alone (report-only).
"""

import argparse
import glob
import json
from collections import defaultdict

from scipy.stats import beta


def cp_upper(k: int, n: int, a: float) -> float:
    return 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))


def cp_lower(k: int, n: int, a: float) -> float:
    return 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))


def load_arm(dirs: list[str], tasks: dict[str, int]) -> tuple[dict[str, bool], list[str]]:
    """{case id: majority outcome}, [case ids whose visits disagree]."""
    votes: dict[str, list[bool]] = defaultdict(list)
    for d in dirs:
        for task, n in tasks.items():
            files = glob.glob(f"{d}/**/samples_{task}_*.jsonl", recursive=True)
            if len(files) != 1:
                raise SystemExit(f"{d}: expected one samples file for {task}, found {len(files)}")
            seen = set()
            for line in open(files[0]):
                r = json.loads(line)
                cid = f"{task}:{r['doc_id']}"
                if cid in seen:
                    raise SystemExit(f"{files[0]}: duplicate case id {cid}")
                seen.add(cid)
                votes[cid].append(bool(r["prompt_level_strict_acc"]))
            if len(seen) != n:
                raise SystemExit(f"{files[0]}: {len(seen)} distinct case ids, declared {n}")
    nvis = len(dirs)
    if any(len(v) != nvis for v in votes.values()):
        raise SystemExit("a case is missing from some visit")
    outcome = {cid: sum(v) * 2 > nvis for cid, v in votes.items()}
    split = sorted(cid for cid, v in votes.items() if 0 < sum(v) < nvis)
    return outcome, split


def stats(cases: list[str], A: dict[str, bool], B: dict[str, bool], margin: float) -> dict:
    n = len(cases)
    b = sum(A[c] and not B[c] for c in cases)
    c_ = sum(B[c] and not A[c] for c in cases)
    U = cp_upper(b, n, 0.025) - cp_lower(c_, n, 0.025)
    return {"n": n, "acc_A": sum(A[c] for c in cases) / n, "acc_B": sum(B[c] for c in cases) / n, "b": b, "c": c_,
            "loss_pts": 100 * (b - c_) / n, "U_pts": 100 * U, "pass": U <= margin}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--a", nargs="+", required=True)
    p.add_argument("--b", nargs="+", required=True)
    p.add_argument("--tasks", nargs="+", required=True, help="task=declared_count ...")
    p.add_argument("--margin", type=float, default=0.01)
    p.add_argument("--json", default="")
    a = p.parse_args()
    tasks = {t.split("=")[0]: int(t.split("=")[1]) for t in a.tasks}
    A, split_a = load_arm(a.a, tasks)
    B, split_b = load_arm(a.b, tasks)
    if set(A) != set(B):
        raise SystemExit("arms hold different case ids")
    total = sum(tasks.values())
    if len(A) != total:
        raise SystemExit(f"pooled panel holds {len(A)} distinct case ids, declared {total}")
    out = {"gate": stats(sorted(A), A, B, a.margin), "margin_pts": 100 * a.margin, "form": "two-CP",
           "report_only": {t: stats(sorted(c for c in A if c.startswith(t + ":")), A, B, a.margin) for t in tasks},
           "visits": {"A": len(a.a), "B": len(a.b)}, "split_cases": {"A": split_a, "B": split_b}}
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "split_cases"}, indent=1))
    print("split cases:", {k: len(v) for k, v in out["split_cases"].items()})


if __name__ == "__main__":
    main()
