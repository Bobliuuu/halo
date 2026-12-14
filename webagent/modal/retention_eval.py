"""Capability retention (does post-training cost general skill?): lm-evaluation-harness chat tasks against a policy
served by vLLM on Modal, same serve line as webagent/modal/app.py.

    MODAL_PROFILE=arnold-17059 modal run webagent/modal/retention_eval.py \
        --tag base --model mistralai/Ministral-3-3B-Instruct-2512-BF16 [--tasks ifeval] [--limit 0]

Greedy (temperature 0), chat template applied by the server. Results: runs/retention/<tag>/ on the haloft-webagent
Volume (lm-eval's results JSON + samples, run.log, summary.json). Run it on the base model and on each checkpoint
with the same --tasks; a drop beyond the base's stderr is the regression the writeup must report.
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
        .run_commands("python3 -m pip install --no-cache-dir --target /opt/lme 'lm_eval[ifeval,api]==0.4.13'")
        .add_local_dir(str(ROOT / "webagent"), "/workspace/webagent", ignore=["**/__pycache__", "modal/*.log"])
    )
else:
    sys.path.insert(0, "/workspace")
    image = modal.Image.debian_slim()

from webagent.modal.app import PORT, V, log, server_down, server_up, vllm_cmd, vol  # noqa: E402

app = modal.App("haloft-retention")


@app.function(image=image, gpu="H100", cpu=8, memory=32768, volumes={V: vol}, timeout=2 * 3600)
def run(tag: str, model: str, tasks: str, limit: int, max_model_len: int = 32768) -> dict:
    out = Path(V) / "runs" / "retention" / tag
    out.mkdir(parents=True, exist_ok=True)
    note = out / "run.log"
    t0 = time.time()
    cmd = vllm_cmd(model, "policy")
    cmd[cmd.index("--max-model-len") + 1] = str(max_model_len)
    proc = server_up(cmd, out / "vllm.log")
    log(f"vLLM up in {time.time() - t0:.0f} s for {model}", note)
    lm = ["python3", "-m", "lm_eval", "run", "--model", "local-chat-completions", "--model_args", "model=policy",
          f"base_url=http://127.0.0.1:{PORT}/v1/chat/completions", "num_concurrent=64", "max_retries=3",
          "tokenized_requests=False", "--tasks", *tasks.split(","), "--apply_chat_template",
          "--gen_kwargs", "max_gen_toks=2048", "temperature=0", "--output_path", str(out / "lm_eval"),
          "--log_samples", "--seed", "1234"]
    if limit:
        lm += ["--limit", str(limit)]
    with open(out / "lm_eval.log", "w") as f:
        rc = subprocess.run(lm, env={**os.environ, "PYTHONPATH": "/opt/lme"}, cwd="/tmp", stdout=f,
                            stderr=subprocess.STDOUT).returncode
    log(f"lm_eval rc {rc} after {time.time() - t0:.0f} s", note)
    server_down(proc)
    results = sorted((out / "lm_eval").glob("**/results_*.json"))
    summary = {"tag": tag, "model": model, "tasks": tasks, "limit": limit, "rc": rc,
               "seconds": round(time.time() - t0), "results": {}}
    if results:
        summary["results"] = json.loads(results[-1].read_text()).get("results", {})
    else:
        summary["log_tail"] = (out / "lm_eval.log").read_text()[-2000:]
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    vol.commit()
    return summary


@app.local_entrypoint()
def main(tag: str, model: str = "mistralai/Ministral-3-3B-Instruct-2512-BF16", tasks: str = "ifeval", limit: int = 0):
    print(json.dumps(run.remote(tag, model, tasks, limit), indent=2))


@app.function(image=image, gpu="H100", cpu=8, memory=32768, volumes={V: vol}, timeout=6 * 3600)
def ifeval_abba(tag: str, arms: dict, order: list[str], tasks: str = "ifeval", max_model_len: int = 32768) -> dict:
    """Same-session A-B-B-A quality gate: one container, the arms served one at a time in ``order``, a warm-up
    request before each, lm-eval (greedy, seed 1234) on every visit. Raw per visit: runs/retention/<tag>/<NN>-<arm>/."""
    import urllib.request

    root = Path(V) / "runs" / "retention" / tag
    root.mkdir(parents=True, exist_ok=True)
    visits = []
    t0 = time.time()
    for step, arm in enumerate(order):
        out = root / f"{step:02d}-{arm}"
        out.mkdir(exist_ok=True)
        cmd = vllm_cmd(arms[arm]["model"], "policy", fmt=arms[arm].get("fmt", "auto"))
        cmd[cmd.index("--max-model-len") + 1] = str(max_model_len)
        proc = server_up(cmd, out / "vllm.log")
        warm = {"model": "policy", "max_tokens": 16, "messages": [{"role": "user", "content": "Say ok."}]}
        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                               data=json.dumps(warm).encode(), headers={"Content-Type": "application/json"}),
                               timeout=300).read()
        lm = ["python3", "-m", "lm_eval", "run", "--model", "local-chat-completions", "--model_args", "model=policy",
              f"base_url=http://127.0.0.1:{PORT}/v1/chat/completions", "num_concurrent=64", "max_retries=3",
              "tokenized_requests=False", "--tasks", *tasks.split(","), "--apply_chat_template",
              "--gen_kwargs", "max_gen_toks=2048", "temperature=0", "--output_path", str(out / "lm_eval"),
              "--log_samples", "--seed", "1234"]
        try:
            with open(out / "lm_eval.log", "w") as f:
                rc = subprocess.run(lm, env={**os.environ, "PYTHONPATH": "/opt/lme"}, cwd="/tmp", stdout=f,
                                    stderr=subprocess.STDOUT).returncode
        finally:
            server_down(proc)
        res = sorted((out / "lm_eval").glob("**/results_*.json"))
        visits.append({"step": step, "arm": arm, "rc": rc, "t": round(time.time() - t0),
                       "results": json.loads(res[-1].read_text()).get("results", {}) if res else {}})
        (root / "manifest.json").write_text(json.dumps({"tag": tag, "arms": arms, "order": order, "visits": visits},
                                                       indent=1))
        vol.commit()
    return {"tag": tag, "seconds": round(time.time() - t0), "visits": len(visits)}


@app.local_entrypoint()
def abba_main(tag: str, spec: str):
    assert os.environ.get("MODAL_PROFILE") == "arnold-17059", "MODAL_PROFILE=arnold-17059"
    sp = json.load(open(spec))
    print(json.dumps(ifeval_abba.remote(tag, sp["arms"], sp["order"], sp.get("tasks", "ifeval")), indent=2))
