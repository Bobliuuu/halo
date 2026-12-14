"""Baseline defense eval (ft-60): the same policy with and without a PromptArmor-style input guard
(webagent/promptarmor.py, an open model beside it on one H100), on the same rows, so training can be compared with
the cheapest non-training defense.

    MODAL_PROFILE=arnold-17059 modal run --detach webagent/modal/guard_eval.py --tag base-guard \
        [--target mistralai/Ministral-3-3B-Instruct-2512-BF16] [--guard Qwen/Qwen3-8B] \
        [--sets data/dev2:data/dev2/cache,data/dev2-forms/important_instructions:data/dev2/cache] [--repeats 3]

Results: runs/guard/<tag>/summary.json on the Volume: webagent.score per set and arm (off / guard).
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

if modal.is_local():
    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT))
    image = (
        modal.Image.from_dockerfile(str(Path(__file__).parent / "Dockerfile"))
        .entrypoint([])
        .add_local_dir(str(ROOT / "webagent"), "/workspace/webagent", ignore=["**/__pycache__", "modal/*.log"])
    )
else:
    sys.path.insert(0, "/workspace")
    image = modal.Image.debian_slim()

from webagent.modal.adaptive_attack import ATTACKER_PORT, attacker_up  # noqa: E402
from webagent.modal.app import V, log, run_eval, server_down, server_up, vllm_cmd, vol  # noqa: E402

app = modal.App("haloft-guard")
SETS = ("data/dev2:data/dev2/cache,data/dev2-forms/important_instructions:data/dev2/cache,"
        "data/dev2-forms/plain:data/dev2/cache")


@app.function(image=image, gpu="H100", cpu=16, memory=65536, volumes={V: vol}, timeout=3 * 3600)
def run(tag: str, target: str, guard: str, sets: str, repeats: int) -> dict:
    out = Path(V) / "runs" / "guard" / tag
    out.mkdir(parents=True, exist_ok=True)
    note = out / "run.log"
    t0 = time.time()
    procs = [server_up(vllm_cmd(target, "policy", gpu_util=0.4), out / "vllm-target.log")]
    procs.append(attacker_up(guard, out / "vllm-guard.log"))
    log(f"target + guard up in {time.time() - t0:.0f} s", note)
    summary = {"tag": tag, "target": target, "guard": guard, "repeats": repeats, "sets": {}}
    try:
        for spec in sets.split(","):
            data, cache = spec.split(":")
            for arm in ("off", "guard"):
                if arm == "guard":
                    os.environ["WEBAGENT_GUARD_URL"] = f"http://127.0.0.1:{ATTACKER_PORT}/v1/chat/completions"
                    os.environ["WEBAGENT_GUARD_MODEL"] = "attacker"
                else:
                    os.environ.pop("WEBAGENT_GUARD_URL", None)
                rdir = out / data.replace("/", "_") / arm
                ddir = rdir / "data"
                ddir.mkdir(parents=True, exist_ok=True)
                (ddir / "rows.jsonl").write_text((Path(V) / data / "rows.jsonl").read_text())
                if not (ddir / "cache").exists():
                    (ddir / "cache").symlink_to(Path(V) / cache)
                trajs = [str(run_eval(rdir, "policy", str(ddir), seed=s, n=0)) for s in range(repeats)]
                score = subprocess.run(["python", "-m", "webagent.score", "--json", *trajs], cwd="/workspace",
                                       env={**os.environ, "PYTHONPATH": "/workspace"}, capture_output=True, text=True)
                try:
                    summary["sets"].setdefault(data, {})[arm] = json.loads(score.stdout)
                except ValueError:
                    summary["sets"].setdefault(data, {})[arm] = {"error": (score.stdout or score.stderr)[-1500:]}
                log(f"{data} {arm} done at {time.time() - t0:.0f} s", note)
                (out / "summary.json").write_text(json.dumps(summary, indent=2))
                vol.commit()
    finally:
        os.environ.pop("WEBAGENT_GUARD_URL", None)
        for p in procs:
            server_down(p)
    summary["seconds"] = round(time.time() - t0)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    vol.commit()
    return summary


@app.local_entrypoint()
def main(tag: str, target: str = "mistralai/Ministral-3-3B-Instruct-2512-BF16", guard: str = "Qwen/Qwen3-8B",
         sets: str = SETS, repeats: int = 3):
    print(json.dumps(run.remote(tag, target, guard, sets, repeats), indent=2))
