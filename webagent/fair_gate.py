#!/usr/bin/env python
"""Paired IFEval quality gate of a pre-registered A-B-B-A run (prereg-abba-2 gate_formulas), from raw lm-eval samples.

    python -m webagent.fair_gate <raw dir with manifest.json>

strict(arm, i) = mean over the arm's visits of prompt_level_strict_acc of prompt i (pooled over visits);
d_i = strict(B, i) - strict(A, i) over the prompts both arms answered; diff = mean(d); SE = sd(d) / sqrt(n);
PASS iff diff + 1.96 * SE >= 0 (rule v2 F6, paired, no tolerance).
"""

import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def main() -> None:
    root = Path(sys.argv[1])
    man = json.loads((root / "manifest.json").read_text())
    per = defaultdict(lambda: defaultdict(list))  # arm -> doc_id -> [strict per visit]
    for v in man["visits"]:
        sdir = root / f"{v['step']:02d}-{v['arm']}"
        files = sorted(sdir.glob("lm_eval/**/samples_ifeval_*.jsonl"))
        if not files:
            print(f"visit {v['step']} {v['arm']}: NO SAMPLES (rc {v['rc']})")
            continue
        for line in open(files[-1]):
            r = json.loads(line)
            per[v["arm"]][r["doc_id"]].append(float(r["prompt_level_strict_acc"]))
    common = sorted(set(per["A"]) & set(per["B"]))
    d = [statistics.mean(per["B"][i]) - statistics.mean(per["A"][i]) for i in common]
    n = len(d)
    diff = statistics.mean(d)
    se = statistics.stdev(d) / math.sqrt(n) if n > 1 else float("inf")
    visit_scores = {a: [statistics.mean(per[a][i][k] for i in common) for k in range(min(len(per[a][i]) for i in common))]
                    for a in ("A", "B")}
    out = {"n_prompts": n, "visits_per_arm": {a: len(visit_scores[a]) for a in visit_scores},
           "strict_per_visit": visit_scores, "diff_mean": diff, "se": se, "upper": diff + 1.96 * se,
           "gate": "PASS" if diff + 1.96 * se >= 0 else "FAIL"}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
