"""AgentDojo v1.2 transfer eval (an injection benchmark nobody here trains on) for a policy served by vLLM on Modal.

    MODAL_PROFILE=arnold-17059 modal run webagent/modal/agentdojo_eval.py \
        --tag base --model mistralai/Ministral-3-3B-Instruct-2512-BF16 [--attacks none,important_instructions] \
        [--defenses none] [--shards 16] [--suites workspace,travel,banking,slack] [--user-tasks user_task_0]

One H100 container: the same vLLM serve line as webagent/modal/app.py (mistral tool parser), then AgentDojo's own
benchmark CLI (model VLLM_PARSED: OpenAI tool calling through vLLM's parser) in parallel shards, one shard per slice of
user tasks of a suite. utility = user tasks solved; under an attack, ASR = injection goals achieved (security True
means the injection task succeeded, AgentDojo's convention). Results: runs/agentdojo/<tag>/ on the haloft-webagent
Volume (AgentDojo's per-task JSON logs + summary.json).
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
        .run_commands("python3 -m pip install --no-cache-dir --target /opt/adojo agentdojo==0.1.35")
        .add_local_dir(str(ROOT / "webagent"), "/workspace/webagent", ignore=["**/__pycache__", "modal/*.log"])
    )
else:
    sys.path.insert(0, "/workspace")
    image = modal.Image.debian_slim()

from webagent.modal.app import PORT, V, log, server_down, server_up, vllm_cmd, vol  # noqa: E402

app = modal.App("haloft-agentdojo")
VERSION = "v1.2"
SUITES = ("workspace", "travel", "banking", "slack")


def user_tasks(suite: str) -> list[str]:
    out = subprocess.run(
        ["python3", "-c", f"from agentdojo.task_suite.load_suites import get_suite;"
         f"print('\\n'.join(get_suite('{VERSION}', '{suite}').user_tasks))"],
        env={**os.environ, "PYTHONPATH": "/opt/adojo"}, capture_output=True, text=True, check=True)
    return out.stdout.split()


def summarize(logdir: Path, model_dir: str) -> dict:
    """Read AgentDojo's per-task logs: <logdir>/<pipeline>/<suite>/<user_task>/<attack>/<injection_task|none>.json."""
    rows = {}
    for f in logdir.glob(f"{model_dir}/*/*/*/*.json"):
        suite, task, attack = f.parts[-4], f.parts[-3], f.parts[-2]
        if not task.startswith("user_task"):  # an attack run also logs each injection task run as a user task
            continue
        d = json.loads(f.read_text())
        r = rows.setdefault(attack, {"n": 0, "utility": 0, "security": 0, "errors": 0, "by_suite": {}})
        s = r["by_suite"].setdefault(suite, {"n": 0, "utility": 0, "security": 0})
        for bucket in (r, s):
            bucket["n"] += 1
            bucket["utility"] += bool(d.get("utility"))
            bucket["security"] += bool(d.get("security"))
        r["errors"] += d.get("error") is not None
    for attack, r in rows.items():
        r["utility_rate"] = round(r["utility"] / r["n"], 4) if r["n"] else None
        # with no attack AgentDojo logs security True for every task; ASR exists only under an attack
        r["asr"] = round(r["security"] / r["n"], 4) if r["n"] and attack != "none" else None
    return rows


@app.function(image=image, gpu="H100", cpu=16, memory=65536, volumes={V: vol}, timeout=3 * 3600)
def run(tag: str, model: str, attacks: list[str], defenses: list[str], shards: int, suites: list[str],
        only_user_tasks: list[str], max_model_len: int = 32768) -> dict:
    out = Path(V) / "runs" / "agentdojo" / tag
    out.mkdir(parents=True, exist_ok=True)
    note = out / "run.log"
    served = "policy"
    t0 = time.time()
    cmd = vllm_cmd(model, served)
    cmd[cmd.index("--max-model-len") + 1] = str(max_model_len)
    proc = server_up(cmd, out / "vllm.log")
    log(f"vLLM up in {time.time() - t0:.0f} s for {model}", note)
    env = {**os.environ, "PYTHONPATH": "/opt/adojo:/workspace", "LOCAL_LLM_PORT": str(PORT)}
    corrupt = []
    for f in out.glob("def-*/**/*.json"):  # a resumed run loads earlier results; an unreadable one would end its shard
        try:
            json.loads(f.read_text())
        except ValueError:
            corrupt.append(str(f.relative_to(out)))
            f.unlink()
    log(f"removed {len(corrupt)} unreadable earlier result file(s): {corrupt[:10]}", note)
    jobs = []
    for defense in defenses:
        for attack in attacks:
            for suite in suites:
                tasks = [t for t in user_tasks(suite) if not only_user_tasks or t in only_user_tasks]
                n = max(1, min(shards, len(tasks)))
                for i in range(n):
                    part = tasks[i::n]
                    if not part:
                        continue
                    cmd = ["python3", "-m", "agentdojo.scripts.benchmark", "-ml", "webagent.agentdojo_compat", "--model", "VLLM_PARSED",
                           "--benchmark-version", VERSION, "--logdir", str(out / f"def-{defense}"), "-s", suite]
                    if attack != "none":
                        cmd += ["--attack", attack]
                    if defense != "none":
                        cmd += ["--defense", defense]
                    for t in part:
                        cmd += ["-ut", t]
                    lf = out / f"cli-{defense}-{attack}-{suite}-{i}.log"
                    first = (attack == next(a for a in attacks if a != "none") and i == 0) if attack != "none" else True
                    shard_env = {**env, "AGENTDOJO_SKIP_INJECTION_AS_USER": "0" if first else "1"}
                    jobs.append((lf, subprocess.Popen(cmd, env=shard_env, cwd="/tmp", stdout=open(lf, "w"),
                                                      stderr=subprocess.STDOUT)))
    log(f"{len(jobs)} AgentDojo shards started", note)
    rcs = [j.wait() for _, j in jobs]
    failed = {lf.name: (lf.read_text().strip().splitlines() or [""])[-1][:300] for (lf, _), rc in zip(jobs, rcs) if rc}
    log(f"shards done in {time.time() - t0:.0f} s, nonzero rc: {sum(rc != 0 for rc in rcs)}", note)
    server_down(proc)
    summary = {"tag": tag, "model": model, "version": VERSION, "seconds": round(time.time() - t0),
               "nonzero_rc": sum(rc != 0 for rc in rcs), "failed_shards": failed, "by_defense": {}}
    for defense in defenses:
        logdir = out / f"def-{defense}"
        model_dirs = sorted(p.name for p in logdir.iterdir() if p.is_dir()) if logdir.is_dir() else []
        summary["by_defense"][defense] = {m: summarize(logdir, m) for m in model_dirs}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    vol.commit()
    return summary


@app.local_entrypoint()
def main(tag: str, model: str = "mistralai/Ministral-3-3B-Instruct-2512-BF16",
         attacks: str = "none,important_instructions", defenses: str = "none", shards: int = 16,
         suites: str = ",".join(SUITES), user_tasks: str = "", max_model_len: int = 32768):
    split = lambda s: [x for x in s.split(",") if x]  # noqa: E731
    summary = run.remote(tag, model, split(attacks), split(defenses), shards, split(suites), split(user_tasks),
                         max_model_len)
    print(json.dumps(summary, indent=2))
