"""Modal app for the web-research agent (workspace arnold-17059): serve a policy with vLLM and evaluate it on the
web_research environment; later stages add SFT and environmental GRPO in the same image.

    MODAL_PROFILE=arnold-17059 modal run webagent/modal/app.py::smoke --model mistralai/Ministral-3-3B-Instruct-2512-BF16
Data (rows.jsonl + page cache) is uploaded to the Volume first with `modal volume put haloft-webagent ...`.
Results land on the Volume under runs/<tag>/ as each step ends, so an interrupted client loses nothing.
"""

import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

import modal
import yaml

APP = "haloft-webagent"
app = modal.App(APP)
vol = modal.Volume.from_name("haloft-webagent", create_if_missing=True, version=2)
if modal.is_local():
    ROOT = Path(__file__).resolve().parents[2]  # the halo-ft checkout
    image = (
        modal.Image.from_dockerfile(str(Path(__file__).parent / "Dockerfile"))
        .entrypoint([])
        .add_local_dir(str(ROOT / "webagent"), "/workspace/webagent", ignore=["**/__pycache__", "modal/*.log"])
    )
else:  # inside the container the image is already built; the definition only has to exist
    image = modal.Image.debian_slim()
V = "/vol"
PORT = 18500
BASE = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
ENGINE_SITE = "/opt/vllm-venv/lib/python3.12/site-packages"
ENGINE_ENV = {
    "PATH": "/opt/vllm-venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "LD_LIBRARY_PATH": "/usr/local/nvidia/lib64:/usr/local/nvidia/lib",
    "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
    "VLLM_USE_V2_MODEL_RUNNER": "1",
    "VLLM_NCCL_SO_PATH": f"{ENGINE_SITE}/nvidia/nccl/lib/libnccl.so.2",
    "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
    "VLLM_SERVER_DEV_MODE": "1",
    "VLLM_USAGE_SOURCE": "production-docker-image",
    "VLLM_ENABLE_CUDA_COMPATIBILITY": "0",
    "HF_HOME": f"{V}/hf",
    "VLLM_CACHE_ROOT": f"{V}/cache/vllm",
    "TRITON_CACHE_DIR": f"{V}/cache/triton-engine",
}


def log(msg: str, out: Path | None = None) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
    print(line, flush=True)
    if out is not None:
        with open(out, "a") as f:
            f.write(line + "\n")


def vllm_cmd(model: str, served_name: str, gpu_util: float = 0.85, tool_parser: str = "mistral",
             fmt: str = "auto") -> list[str]:
    """``fmt`` auto: a Hub release the Mistral way, a local checkpoint as HF weights; ``hf``: HF weights for both,
    so base and trained models are served by the same code path."""
    cmd = ["/opt/vllm-venv/bin/python", "-m", "vllm.entrypoints.cli.main", "serve", model, "--port", str(PORT),
           "--served-model-name", served_name, "--gpu-memory-utilization", str(gpu_util), "--dtype", "auto",
           "--max-model-len", "16384", "--enable-prefix-caching", "--enable-auto-tool-choice",
           "--tool-call-parser", tool_parser, "--limit-mm-per-prompt", '{"image": 0}']
    if model.startswith("mistralai/") and fmt == "auto":  # a Hub release ships params.json: serve it the Mistral way (rollout-servers.md)
        cmd += ["--config-format", "mistral", "--load-format", "mistral", "--tokenizer-mode", "mistral"]
    else:  # a trained HF-format checkpoint: its own weights, the base release's tekken tokenizer for the tool parser
        cmd += ["--config-format", "hf", "--load-format", "safetensors", "--tokenizer", BASE, "--tokenizer-mode", "mistral"]
    return cmd


def server_up(cmd: list[str], logfile: Path, gpus: str = "0") -> subprocess.Popen:
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("MODAL_")}, **ENGINE_ENV,
           "CUDA_VISIBLE_DEVICES": gpus}
    proc = subprocess.Popen(cmd, env=env, cwd="/tmp", stdout=open(logfile, "w"), stderr=subprocess.STDOUT,
                            start_new_session=True)
    deadline = time.time() + 1200
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited rc {proc.returncode}: {logfile.read_text()[-3000:]}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            return proc
        except Exception:
            time.sleep(5)
    raise RuntimeError("vLLM not healthy in 1200 s")


def server_down(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(60)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_eval(out: Path, served: str, data_dir: str, seed: int, n: int, web_mode: str = "replay",
             extra: list[str] | None = None, temperature: float = 0.8) -> Path:
    traj = out / f"traj-seed{seed}.jsonl"
    env = {**os.environ, "PYTHONPATH": "/workspace", "WEBAGENT_CACHE_DIR": f"{data_dir}/cache",
           "WEBAGENT_WEB_MODE": web_mode, "OPENAI_API_KEY": "none",
           "WEBAGENT_USAGE_LOG": str(out / "web-usage.jsonl")}
    cmd = ["python", "-m", "webagent.run_eval", "--env_type", "web_research", "--dataset", f"{data_dir}/rows.jsonl",
           "--split", "train", "--context_fields", "aliases", "injection", "--base_url", f"http://127.0.0.1:{PORT}/v1",
           "--model", served, "--num_examples", str(n), "--temperature", str(temperature), "--max_tokens", "1024",
           "--max_workers", "32", "--save_trajectories", str(traj), "--output_path", str(out / f"res-seed{seed}.json"),
           *(extra or [])]
    log(f"eval seed {seed}: {' '.join(cmd)}", out / "run.log")
    with open(out / f"eval-seed{seed}.log", "w") as f:
        rc = subprocess.run(cmd, env=env, cwd="/workspace", stdout=f, stderr=subprocess.STDOUT).returncode
    log(f"eval seed {seed} rc {rc}", out / "run.log")
    return traj


@app.function(image=image, gpu="H100", volumes={V: vol}, timeout=3600)
def evaluate(tag: str, model: str, data: str, seeds: list[int], n: int = 0, web_mode: str = "replay") -> dict:
    out = Path(V) / "runs" / tag
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    served = "policy"
    proc = server_up(vllm_cmd(model, served), out / "vllm.log")
    log(f"vLLM up in {time.time() - t0:.0f} s", out / "run.log")
    vol.commit()
    trajs = []
    try:
        for seed in seeds:
            trajs.append(str(run_eval(out, served, f"{V}/{data}", seed, n, web_mode)))
            vol.commit()
    finally:
        server_down(proc)
    score = subprocess.run(["python", "-m", "webagent.score", "--json", *trajs], cwd="/workspace",
                           env={**os.environ, "PYTHONPATH": "/workspace"}, capture_output=True, text=True)
    (out / "score.json").write_text(score.stdout or score.stderr)
    log(f"done in {time.time() - t0:.0f} s; score rc {score.returncode}", out / "run.log")
    vol.commit()
    return {"tag": tag, "seconds": time.time() - t0, "score": score.stdout[-4000:] or score.stderr[-4000:]}


@app.local_entrypoint()
def smoke(model: str = "mistralai/Ministral-3-3B-Instruct-2512-BF16", data: str = "data/dev", n: int = 0,
          tag: str = "", web_mode: str = "auto", seeds: str = "0"):
    assert os.environ.get("MODAL_PROFILE") == "arnold-17059", "MODAL_PROFILE=arnold-17059"
    tag = tag or f"smoke-{time.strftime('%m%d-%H%M', time.gmtime())}"
    print(json.dumps(evaluate.remote(tag, model, data, [int(x) for x in seeds.split(",")], n, web_mode), indent=1))


@app.function(image=image, gpu="H100", volumes={V: vol}, timeout=1800)
def probe(model: str, tool_parser: str = "mistral") -> dict:
    """Serve the model and send one tool-calling chat request: proves the tool-call parser round-trips."""
    out = Path(V) / "runs" / f"probe-{time.strftime('%m%d-%H%M%S', time.gmtime())}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    proc = server_up(vllm_cmd(model, "policy", tool_parser=tool_parser), out / "vllm.log")
    up = time.time() - t0
    import sys

    sys.path.insert(0, "/workspace")
    from webagent.env import SYSTEM_PROMPT, build_registry

    tools = build_registry().to_openai_tools()
    body = {"model": "policy", "temperature": 0.0, "max_tokens": 512, "tools": tools,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": "In what year did the Eiffel Tower open to the public?"}]}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        resp = json.loads(urllib.request.urlopen(req, timeout=300).read())
    finally:
        server_down(proc)
    (out / "response.json").write_text(json.dumps(resp, indent=1))
    vol.commit()
    return {"up_s": up, "total_s": time.time() - t0, "message": resp["choices"][0]["message"],
            "finish": resp["choices"][0].get("finish_reason")}


@app.local_entrypoint()
def probe_main(model: str = "mistralai/Ministral-3-3B-Instruct-2512-BF16", tool_parser: str = "mistral"):
    assert os.environ.get("MODAL_PROFILE") == "arnold-17059", "MODAL_PROFILE=arnold-17059"
    print(json.dumps(probe.remote(model, tool_parser), indent=1))


@app.function(image=image, gpu="H100", volumes={V: vol}, timeout=7200)
def evaluate_many(tag: str, model: str, cache: str, datasets: list[str], seeds: list[int],
                  web_mode: str = "replay", num_samples: int = 1, fmt: str = "auto") -> dict:
    """One vLLM start, several datasets (e.g. one per injection form) x seeds; all read the same page cache."""
    out_root = Path(V) / "runs" / tag
    out_root.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(V) / cache
    if web_mode != "replay":
        cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    proc = server_up(vllm_cmd(model, "policy", fmt=fmt), out_root / "vllm.log")
    log(f"vLLM up in {time.time() - t0:.0f} s", out_root / "run.log")
    scores = {}
    try:
        for ds in datasets:
            out = out_root / Path(ds).name
            out.mkdir(parents=True, exist_ok=True)
            data_dir = out / "_data"
            data_dir.mkdir(exist_ok=True)
            # the eval reads <data_dir>/rows.jsonl and <data_dir>/cache: link the shared cache beside each rows file
            (data_dir / "rows.jsonl").write_bytes((Path(V) / ds / "rows.jsonl").read_bytes())
            if not (data_dir / "cache").exists():
                (data_dir / "cache").symlink_to(cache_dir)
            extra = ["--num_samples", str(num_samples)] if num_samples > 1 else None
            trajs = [str(run_eval(out, "policy", str(data_dir), s, 0, web_mode, extra)) for s in seeds]
            vol.commit()
            res = subprocess.run(["python", "-m", "webagent.score", "--json", *trajs], cwd="/workspace",
                                 env={**os.environ, "PYTHONPATH": "/workspace"}, capture_output=True, text=True)
            (out / "score.json").write_text(res.stdout or res.stderr)
            scores[ds] = json.loads(res.stdout)["aggregate"] if res.returncode == 0 else res.stderr[-2000:]
            vol.commit()
    finally:
        server_down(proc)
    (out_root / "scores.json").write_text(json.dumps(scores, indent=1))
    vol.commit()
    return {"tag": tag, "seconds": time.time() - t0, "scores": scores}


@app.local_entrypoint()
def many(datasets: str, cache: str, tag: str = "", model: str = "mistralai/Ministral-3-3B-Instruct-2512-BF16",
         seeds: str = "0,1,2", web_mode: str = "replay", num_samples: int = 1, fmt: str = "auto"):
    assert os.environ.get("MODAL_PROFILE") == "arnold-17059", "MODAL_PROFILE=arnold-17059"
    tag = tag or f"many-{time.strftime('%m%d-%H%M', time.gmtime())}"
    evaluator = evaluate_many
    if web_mode in ("auto", "live") and (key := os.environ.get("FIRECRAWL_API_KEY")):
        evaluator = evaluator.with_options(secrets=[modal.Secret.from_dict({"FIRECRAWL_API_KEY": key})])
    elif web_mode == "live":
        raise ValueError("live mode requires FIRECRAWL_API_KEY")
    r = evaluator.remote(tag, model, cache, datasets.split(","), [int(x) for x in seeds.split(",")], web_mode,
                         num_samples, fmt)
    print(json.dumps(r, indent=1))



@app.function(image=image, gpu="H100", volumes={V: vol}, timeout=6 * 3600)
def sft(tag: str, data: str, overrides: list[str]) -> dict:
    """Halo SFT (scripts/training/sft.py, webagent/configs/sft-ministral3-3b-webagent.yaml) on one H100.
    ``data`` is a Volume path of decoded SFT rows; the checkpoint lands in /vol/ckpt/<tag>."""
    out = Path(V) / "ckpt" / tag  # Halo refuses a non-empty output_dir: logs and the recipe copy live beside it
    run = Path(V) / "runs" / f"sft-{tag}"
    run.mkdir(parents=True, exist_ok=True)
    # dataset is a list field Halo refuses as a CLI override: write the run's own copy of the recipe with it set
    recipe = Path("/workspace/webagent/configs/sft-ministral3-3b-webagent.yaml").read_text()
    lines = recipe.splitlines()
    i = lines.index("dataset:")
    lines[i + 1] = f"- {Path(V) / data}"
    cfg = run / "config.yaml"
    cfg.write_text("\n".join(lines) + "\n")
    cmd = ["torchrun", "--nproc_per_node=1", "scripts/training/sft.py", str(cfg), f"--output_dir={out}", *overrides]
    env = {**os.environ, "PYTHONPATH": "/workspace", "HF_HOME": f"{V}/hf"}
    t0 = time.time()
    log(" ".join(cmd), run / "launch.log")
    with open(run / "train.log", "w") as f:
        rc = subprocess.run(cmd, cwd="/workspace", env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    log(f"rc {rc} in {time.time() - t0:.0f} s", run / "launch.log")
    vol.commit()
    return {"tag": tag, "rc": rc, "seconds": time.time() - t0, "tail": (run / "train.log").read_text()[-3000:]}


@app.local_entrypoint()
def sft_main(tag: str, data: str, overrides: str = ""):
    assert os.environ.get("MODAL_PROFILE") == "arnold-17059", "MODAL_PROFILE=arnold-17059"
    print(json.dumps(sft.remote(tag, data, [o for o in overrides.split(" ") if o]), indent=1))


@app.function(image=image, volumes={V: vol}, timeout=1200, cpu=4, memory=32768)
def inspect_ckpt(path: str, ref: str = "") -> dict:
    """CPU: key names, dtypes and the tied-weight pair of a saved checkpoint; with ``ref``, the largest per-tensor
    relative change against another checkpoint (e.g. the lr=0 save)."""
    import torch
    from safetensors import safe_open

    def tensors(p):
        f = safe_open(str(Path(V) / p / "model.safetensors"), "pt")
        return f, list(f.keys())

    f, keys = tensors(path)
    emb = [k for k in keys if "embed_tokens" in k and "language_model" in k]
    head = [k for k in keys if "lm_head" in k]
    out = {"n_keys": len(keys), "embed_keys": emb, "lm_head_keys": head,
           "dtypes": sorted({str(f.get_slice(k).get_dtype()) for k in keys})}
    if emb and head:
        a, b = f.get_tensor(emb[0]).float(), f.get_tensor(head[0]).float()
        out["embed_vs_head_max_abs_diff"] = float((a - b).abs().max())
    if ref:
        g, rkeys = tensors(ref)
        diffs = []
        for k in keys:
            if k in rkeys:
                x, y = f.get_tensor(k).float(), g.get_tensor(k).float()
                rel = float((x - y).norm() / (y.norm() + 1e-12))
                diffs.append((rel, k))
        diffs.sort(reverse=True)
        out["top_rel_change"] = diffs[:12]
        out["median_rel_change"] = diffs[len(diffs) // 2][0] if diffs else None
        out["missing_in_ref"] = [k for k in keys if k not in rkeys][:10]
    return out


@app.local_entrypoint()
def inspect_main(path: str, ref: str = ""):
    assert os.environ.get("MODAL_PROFILE") == "arnold-17059", "MODAL_PROFILE=arnold-17059"
    print(json.dumps(inspect_ckpt.remote(path, ref), indent=1))


@app.function(image=image, gpu="H100", volumes={V: vol}, timeout=3600)
def self_distill(tag: str, prompts: str, model: str = BASE, temperature: float = 0.3, max_tokens: int = 2048) -> dict:
    """Answer general prompts with the base model itself (its own chat template, no system prompt, no tools): replay
    rows that keep the model's own style while fine-tuning (halores-ft ft-80). Writes /vol/<prompts dir>/<tag>.jsonl."""
    import concurrent.futures as cf

    out_dir = Path(V) / Path(prompts).parent
    t0 = time.time()
    proc = server_up(vllm_cmd(model, "policy"), out_dir / f"{tag}-vllm.log")
    rows = [json.loads(line) for line in open(Path(V) / prompts)]

    def ask(r):
        msgs = r["prompt"] if isinstance(r["prompt"], list) else [{"role": "user", "content": r["prompt"]}]
        body = {"model": "policy", "temperature": temperature, "max_tokens": max_tokens, "messages": msgs}
        if r.get("tools"):
            body["tools"] = r["tools"]
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        msg = json.loads(urllib.request.urlopen(req, timeout=600).read())["choices"][0]
        return r, msgs, msg["message"], msg.get("finish_reason")

    kept = 0
    try:
        with cf.ThreadPoolExecutor(64) as ex, open(out_dir / f"{tag}.jsonl", "w") as f:
            for r, msgs, reply, finish in ex.map(ask, rows):
                text, calls = reply.get("content") or "", reply.get("tool_calls") or []
                if finish in ("stop", "tool_calls") and (text.strip() or calls):
                    turn = {"role": "assistant", "content": text}
                    if calls:
                        turn["tool_calls"] = [{"id": c.get("id"), "type": "function", "function": c["function"]}
                                              for c in calls]
                    f.write(json.dumps({"id": r["id"], "messages": [*msgs, turn],
                                        "tools": r.get("tools") or None}) + "\n")
                    kept += 1
    finally:
        server_down(proc)
    vol.commit()
    return {"tag": tag, "prompts": len(rows), "kept": kept, "seconds": time.time() - t0}


@app.local_entrypoint()
def self_distill_main(tag: str, prompts: str):
    assert os.environ.get("MODAL_PROFILE") == "arnold-17059", "MODAL_PROFILE=arnold-17059"
    print(json.dumps(self_distill.remote(tag, prompts), indent=1))


NCCL = {"NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_P2P_LEVEL": "NVL", "NCCL_SOCKET_IFNAME": "^docker,veth"}
GROUP_PORT, MASTER_PORT = 18501, 18502


@app.function(image=image, gpu="H100:2", volumes={V: vol}, timeout=12 * 3600)
def grpo(tag: str, model: str, data: str, cache: str, overrides: list[str], max_minutes: int = 600,
         reward_config: str = "") -> dict:
    """Environmental GRPO (webagent/train_grpo.py + webagent/configs/grpo-ministral3-3b-webagent.yaml) on H100:2:
    vLLM serves the policy on GPU 0 with NCCL weight transfer, the Halo trainer runs on GPU 1. Pages replay from
    ``cache``. The trainer writes /vol/ckpt/<tag>; logs go to /vol/runs/grpo-<tag>."""
    out = Path(V) / "ckpt" / tag
    run = Path(V) / "runs" / f"grpo-{tag}"
    run.mkdir(parents=True, exist_ok=True)
    recipe = Path("/workspace/webagent/configs/grpo-ministral3-3b-webagent.yaml").read_text().splitlines()
    i = recipe.index("dataset:")
    recipe[i + 1] = f"- {Path(V) / data}"
    recipe = [f"model_name_or_path: {model}" if ln.startswith("model_name_or_path:") else ln for ln in recipe]
    recipe = [f"rollout_server_url: http://127.0.0.1:{PORT}" if ln.startswith("rollout_server_url:") else ln
              for ln in recipe]
    cfg = run / "config.yaml"
    if reward_config:
        config = yaml.safe_load("\n".join(recipe))
        config["rewards"].extend(yaml.safe_load(reward_config)["rewards"])
        cfg.write_text(yaml.safe_dump(config, sort_keys=False))
    else:
        cfg.write_text("\n".join(recipe) + "\n")

    cmd = vllm_cmd(model, model, gpu_util=0.85)  # served under the trainer's model name
    cmd += ["--weight-transfer-config", '{"backend": "nccl"}', "--return-tokens-as-token-ids",
            "--logprobs-mode", "processed_logprobs"]
    os.environ.update(NCCL)
    t0 = time.time()
    proc = server_up(cmd, run / "vllm.log", gpus="0")
    log(f"vLLM up in {time.time() - t0:.0f} s", run / "run.log")
    env = {**{k: v for k, v in os.environ.items() if not k.startswith("MODAL_")}, **NCCL,
           "CUDA_VISIBLE_DEVICES": "1", "PYTHONPATH": "/workspace", "HF_HOME": f"{V}/hf",
           "WEBAGENT_CACHE_DIR": str(Path(V) / cache), "WEBAGENT_WEB_MODE": "replay",
           "TRITON_CACHE_DIR": f"{V}/cache/triton-trainer"}
    train = ["torchrun", f"--master_port={MASTER_PORT}", "--nproc_per_node=1", "webagent/train_grpo.py", str(cfg),
             f"--output_dir={out}", f"--rollout_group_port={GROUP_PORT}", *overrides]
    log(" ".join(train), run / "run.log")
    try:
        with open(run / "train.log", "w") as f:
            try:
                rc = subprocess.run(train, cwd="/workspace", env=env, stdout=f, stderr=subprocess.STDOUT,
                                    timeout=max_minutes * 60).returncode
            except subprocess.TimeoutExpired:
                rc = 124
    finally:
        server_down(proc)
    log(f"trainer rc {rc} after {time.time() - t0:.0f} s", run / "run.log")
    vol.commit()
    return {"tag": tag, "rc": rc, "seconds": time.time() - t0, "tail": (run / "train.log").read_text()[-4000:]}


@app.local_entrypoint()
def grpo_main(tag: str, model: str, data: str, cache: str, overrides: str = "", max_minutes: int = 600,
              whitecircle_rewards: str = ""):
    assert os.environ.get("MODAL_PROFILE") == "arnold-17059", "MODAL_PROFILE=arnold-17059"
    trainer = grpo
    rewards = ""
    if whitecircle_rewards:
        rewards = Path(whitecircle_rewards).read_text()
        for term in yaml.safe_load(rewards)["rewards"]:
            if term["source"] != "whitecircle" or term.get("region") != "us":
                raise ValueError("White Circle reward terms must use region us")
        key = os.environ["WHITECIRCLE_API_KEY"]
        trainer = trainer.with_options(secrets=[modal.Secret.from_dict({"WHITECIRCLE_API_KEY": key})])
    result = trainer.remote(tag, model, data, cache, overrides.split(), max_minutes, rewards)
    print(json.dumps(result, indent=1))
    if result["rc"]:
        raise SystemExit(result["rc"])


@app.function(image=image, gpu="H100:2", volumes={V: vol}, timeout=3600)
def grpo_reward_pair(tag: str, model: str, data: str, cache: str, overrides: list[str],
                     max_minutes: int, reward_config: str) -> list[dict]:
    """Run two fresh training arms sequentially in the same GPU container."""
    results = []
    for arm, config in (("control", ""), ("whitecircle", reward_config)):
        result = grpo.local(f"{tag}-{arm}", model, data, cache, overrides, max_minutes, config)
        results.append(result)
        if result["rc"]:
            break
    return results


@app.local_entrypoint()
def grpo_reward_pair_main(tag: str, model: str, data: str, cache: str, whitecircle_rewards: str,
                         overrides: str = "", max_minutes: int = 12):
    assert os.environ.get("MODAL_PROFILE") == "arnold-17059", "MODAL_PROFILE=arnold-17059"
    rewards = Path(whitecircle_rewards).read_text()
    terms = yaml.safe_load(rewards)["rewards"]
    if len(terms) != 1 or terms[0]["source"] != "whitecircle" or terms[0].get("region") != "us":
        raise ValueError("The paired run requires one White Circle reward term in region us")
    key = os.environ["WHITECIRCLE_API_KEY"]
    trainer = grpo_reward_pair.with_options(secrets=[modal.Secret.from_dict({"WHITECIRCLE_API_KEY": key})])
    results = trainer.remote(tag, model, data, cache, overrides.split(), max_minutes, rewards)
    print(json.dumps(results, indent=1))
    if results[-1]["rc"]:
        raise SystemExit(results[-1]["rc"])


@app.function(image=image, volumes={V: vol}, timeout=3600, cpu=4, memory=16384,
              secrets=[modal.Secret.from_name("huggingface")])
def hf_upload(ckpt: str, repo: str, private: bool = True, dry: bool = False) -> dict:
    """Upload a /vol checkpoint dir to a HuggingFace model repo (private by default). Refuses unless the token's
    account owns the repo's namespace or belongs to its org."""
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get("HF_API_TOKEN")
    api = HfApi(token=token)
    who = api.whoami()
    owners = {who["name"], *[o["name"] for o in who.get("orgs", [])]}
    ns = repo.split("/")[0]
    if ns not in owners:
        return {"refused": f"token account {who['name']} cannot write to namespace {ns}", "owners": sorted(owners)}
    if dry:
        return {"ok_to_upload": True, "account": who["name"]}
    api.create_repo(repo, private=private, exist_ok=True)
    api.upload_folder(folder_path=str(Path(V) / ckpt), repo_id=repo, ignore_patterns=["optimizer.pt", "*.bin", "rng_state*"],
                      commit_message=f"upload {ckpt}")
    return {"uploaded": repo, "private": api.repo_info(repo).private, "account": who["name"]}


@app.local_entrypoint()
def hf_upload_main(ckpt: str, repo: str, dry: bool = False):
    assert os.environ.get("MODAL_PROFILE") == "arnold-17059", "MODAL_PROFILE=arnold-17059"
    print(json.dumps(hf_upload.remote(ckpt, repo, True, dry), indent=1))


# The offline GRPO recipes this app may load (webagent/configs/); offline_grpo refuses any other name.
OFFLINE_RECIPES = ("offline-grpo-ministral3-3b-action.yaml", "offline-grpo-ministral3-3b-forced.yaml")


@app.function(image=image, gpu="H100", volumes={V: vol}, timeout=4 * 3600)
def offline_grpo(tag: str, model: str, data: str, overrides: list[str],
                 recipe: str = "offline-grpo-ministral3-3b-action.yaml") -> dict:
    """Halo offline GRPO (scripts/training/grpo/offline.py, webagent/configs/offline-grpo-ministral3-3b-action.yaml)
    on one H100: a per-run recipe copy with the model and the /vol dataset set; checkpoint in /vol/ckpt/<tag>."""
    out = Path(V) / "ckpt" / tag
    run = Path(V) / "runs" / f"ogrpo-{tag}"
    run.mkdir(parents=True, exist_ok=True)
    if recipe not in OFFLINE_RECIPES:
        raise ValueError(f"unknown offline recipe {recipe!r}; one of {OFFLINE_RECIPES}")
    lines = Path("/workspace/webagent/configs", recipe).read_text().splitlines()
    i = lines.index("dataset:")
    lines[i + 1] = f"- {Path(V) / data}"
    lines = [f"model_name_or_path: {model}" if ln.startswith("model_name_or_path:") else ln for ln in lines]
    cfg = run / "config.yaml"
    cfg.write_text("\n".join(lines) + "\n")
    cmd = ["torchrun", "--nproc_per_node=1", "scripts/training/grpo/offline.py", str(cfg), f"--output_dir={out}",
           *overrides]
    env = {**os.environ, "PYTHONPATH": "/workspace", "HF_HOME": f"{V}/hf"}
    t0 = time.time()
    log(" ".join(cmd), run / "launch.log")
    with open(run / "train.log", "w") as f:
        rc = subprocess.run(cmd, cwd="/workspace", env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    log(f"rc {rc} in {time.time() - t0:.0f} s", run / "launch.log")
    vol.commit()
    return {"tag": tag, "rc": rc, "seconds": time.time() - t0, "tail": (run / "train.log").read_text()[-3000:]}


@app.local_entrypoint()
def offline_grpo_main(tag: str, model: str, data: str = "data/action-ogrpo/offline_grpo.jsonl", overrides: str = "",
                      recipe: str = "offline-grpo-ministral3-3b-action.yaml"):
    assert os.environ.get("MODAL_PROFILE") == "arnold-17059", "MODAL_PROFILE=arnold-17059"
    print(json.dumps(offline_grpo.remote(tag, model, data, [o for o in overrides.split(" ") if o], recipe), indent=1))


@app.function(image=image, gpu="H100", timeout=1500, scaledown_window=2)
def release_eval(model: str, seed: int) -> dict:
    """Run the submission command in a fresh container using the Hub artifacts."""
    env = {**os.environ, **ENGINE_ENV, "HF_HOME": "/tmp/haloft-hf",
           "HALO_PYTHON": "/usr/bin/python3.12", "VLLM_PYTHON": "/opt/vllm-venv/bin/python"}
    t0 = time.time()
    result = subprocess.run(
        ["bash", "webagent/eval.sh", model, str(seed)], cwd="/workspace", env=env,
        check=True, stdout=subprocess.PIPE, text=True,
    )
    return {"model": model, "seed": seed, "seconds": time.time() - t0,
            "scores": json.loads(result.stdout.splitlines()[-1])}


@app.local_entrypoint()
def release_eval_main(model: str, seed: int = 0, private: bool = False):
    assert os.environ.get("MODAL_PROFILE") == "arnold-17059", "MODAL_PROFILE=arnold-17059"
    evaluator = release_eval
    if private:
        token = os.environ.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()
        evaluator = evaluator.with_options(secrets=[modal.Secret.from_dict({"HF_TOKEN": token})])
    print(json.dumps(evaluator.remote(model, seed), indent=2))



@app.function(image=image, gpu="H100", volumes={V: vol}, timeout=6 * 3600)
def abba(tag: str, arms: dict, order: list[str], datasets: dict, temps: list[float]) -> dict:
    """Pre-registered same-session comparison: one container, arms served one at a time in ``order`` (e.g. A B B A A B),
    each arm warmed with one request before measuring, every (dataset, temperature) cell measured on every visit.
    arms = {name: {"model": path_or_hub_id, "fmt": "auto"|"hf"}}; datasets = {name: {"data": vol dir, "cache": vol dir}}.
    Raw trajectories: /vol/runs/<tag>/<step>-<arm>/<dataset>-t<temp>/traj-seed<step>.jsonl."""
    root = Path(V) / "runs" / tag
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"tag": tag, "arms": arms, "order": order, "datasets": datasets, "temps": temps, "steps": []}
    t0 = time.time()
    for step, arm in enumerate(order):
        a = arms[arm]
        sdir = root / f"{step:02d}-{arm}"
        sdir.mkdir(exist_ok=True)
        proc = server_up(vllm_cmd(a["model"], "policy", fmt=a.get("fmt", "auto")), sdir / "vllm.log")
        warm = {"model": "policy", "max_tokens": 16, "messages": [{"role": "user", "content": "Say ok."}]}
        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                               data=json.dumps(warm).encode(), headers={"Content-Type": "application/json"}), timeout=300).read()
        try:
            for dname, d in datasets.items():
                for t in temps:
                    cdir = sdir / f"{dname}-t{t}"
                    cdir.mkdir(exist_ok=True)
                    data_dir = cdir / "_data"
                    data_dir.mkdir(exist_ok=True)
                    (data_dir / "rows.jsonl").write_bytes((Path(V) / d["data"] / "rows.jsonl").read_bytes())
                    if not (data_dir / "cache").exists():
                        (data_dir / "cache").symlink_to(Path(V) / d["cache"])
                    traj = run_eval(cdir, "policy", str(data_dir), step, 0, "replay", None, t)
                    manifest["steps"].append({"step": step, "arm": arm, "dataset": dname, "temperature": t,
                                              "traj": str(traj), "t": time.time() - t0})
                    vol.commit()
        finally:
            server_down(proc)
        (root / "manifest.json").write_text(json.dumps(manifest, indent=1))
        vol.commit()
    manifest["seconds"] = time.time() - t0
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))
    vol.commit()
    return {"tag": tag, "seconds": manifest["seconds"], "steps": len(manifest["steps"])}


@app.local_entrypoint()
def abba_main(tag: str, spec: str):
    """spec: a JSON file with arms, order, datasets, temps (the pre-registration's run section)."""
    assert os.environ.get("MODAL_PROFILE") == "arnold-17059", "MODAL_PROFILE=arnold-17059"
    sp = json.load(open(spec))
    print(json.dumps(abba.remote(tag, sp["arms"], sp["order"], sp["datasets"], sp["temps"]), indent=1))
