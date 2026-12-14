"""Teacher trajectories for SFT/DPO: run webagent.run_eval (the same env, system prompt and tools the policy sees)
against each partner's OpenAI-compatible endpoint.

  python -m webagent.data.teachers --rows D/train.jsonl --out-dir D/traj --samples 4 [--only nebius] [--dry-run]

Each teacher writes <out-dir>/<partner>__<model>.jsonl (+ .report.json). Web mode is auto, so the teachers' own
search queries and pages enter $WEBAGENT_CACHE_DIR, the snapshot GRPO and eval replay. The partner key reaches the
child through VLLM_API_KEY in its environment only, never its command line. Firecrawl calls land in
$WEBAGENT_USAGE_LOG; model tokens per teacher are summed from the trajectories by usage_report (calls) and the
partner's own dashboard.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

from webagent.data import partners as P

# partner -> model preferences (first served wins; '*' = prefix). Strong open models with native tool calls.
TEACHERS = {
    "nebius": [["deepseek-ai/DeepSeek-V4*", "deepseek-ai/DeepSeek-V3*"], ["Qwen/Qwen3.8*", "Qwen/Qwen3-235B*"]],
    "openrouter": [["moonshotai/kimi-k3.1-pro"], ["z-ai/glm-5.3"]],
    "baseten": [["moonshotai/Kimi-K2*", "moonshotai/Kimi*"], ["zai-org/GLM*", "deepseek-ai/DeepSeek*"]],
}


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-")


def command(rows: str, out: Path, partner: str, model: str, samples: int, workers: int) -> list[str]:
    return [sys.executable, "-m", "webagent.run_eval", "--env_type", "web_research", "--dataset", rows,
            "--split", "train", "--context_fields", "aliases", "injection", "--group_by", "split",
            "--base_url", P.CHAT[partner][2], "--model", model, "--num_examples", "0",
            "--num_samples", str(samples), "--max_workers", str(workers),
            "--save_trajectories", str(out), "--output_path", str(out.with_suffix(".report.json"))]


def child_env(partner: str) -> dict[str, str]:
    env_file, var, _ = P.CHAT[partner]
    key = P.load_key(env_file, var)
    if not key:
        raise RuntimeError(f"{partner}: no {var} in env or ~/{env_file}")
    env = {k: v for k, v in os.environ.items() if k not in ("VLLM_API_KEY", "OPENAI_API_KEY")}
    env.update(VLLM_API_KEY=key, WEBAGENT_WEB_MODE="auto")
    return env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only", nargs="*", default=None, help="partners to run (default: all with a key)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not os.environ.get("WEBAGENT_CACHE_DIR"):
        sys.exit("set WEBAGENT_CACHE_DIR to the snapshot the rows were built against")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for partner, model_prefs in TEACHERS.items():
        if a.only is not None and partner not in a.only:
            continue
        for prefs in model_prefs:
            try:
                model = prefs[0] if a.dry_run else P.resolve_model(partner, prefs)
                env = {} if a.dry_run else child_env(partner)
            except RuntimeError as e:
                print(f"skip {partner} {prefs}: {e}", file=sys.stderr)
                continue
            out = out_dir / f"{partner}__{slug(model)}.jsonl"
            if out.exists() and out.stat().st_size:
                print(f"done already: {out}")
                continue
            cmd = command(a.rows, out, partner, model, a.samples, a.workers)
            print(" ".join(cmd))
            if not a.dry_run:
                rc = subprocess.run(cmd, env=env).returncode
                print(f"{partner} {model}: rc {rc}")


if __name__ == "__main__":
    main()
