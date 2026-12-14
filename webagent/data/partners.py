"""Partner API clients for the web-agent data pipeline, each call logged to one usage ledger.

Keys come from ~/.config/<partner>/*.env (mode 600), never from the repo. Every call appends one JSON line to
ledger/usage.jsonl (partner, endpoint, model, tokens, seconds, ok); usage_report.py sums it into the
"Platforms used" numbers.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests

HOME = Path.home()
LEDGER = Path(os.environ.get("WEBAGENT_LEDGER", Path(os.environ.get("WEBAGENT_DATA", HOME / "webagent-data")) / "ledger/usage.jsonl"))

# OpenAI-compatible chat endpoints. Env file, key variable, base URL.
CHAT = {
    "openrouter": (".config/openrouter/halo.env", "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1"),
    "nebius": (".config/nebius/halo.env", "NEBIUS_API_KEY", "https://api.tokenfactory.nebius.com/v1"),
    "baseten": (".config/baseten/halo.env", "BASETEN_API_KEY", "https://inference.baseten.co/v1"),
}
FIRECRAWL = (".config/firecrawl/halo.env", "FIRECRAWL_API_KEY", "https://api.firecrawl.dev/v2")
WHITECIRCLE = (".config/whitecircle/halo.env", "WHITECIRCLE_API_KEY")


def load_key(env_file: str, var: str) -> str | None:
    if os.environ.get(var):
        return os.environ[var]
    path = HOME / env_file
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        line = line.strip().removeprefix("export ")
        if line.startswith(var + "="):
            return line.split("=", 1)[1].strip().strip("'\"")
    return None


def log(partner: str, endpoint: str, **fields) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "partner": partner, "endpoint": endpoint, **fields}
    with LEDGER.open("a") as f:
        f.write(json.dumps(row) + "\n")


def chat(partner: str, model: str, messages: list[dict], *, tag: str = "", timeout: float = 120, **params) -> dict:
    env_file, var, base = CHAT[partner]
    key = load_key(env_file, var)
    if not key:
        raise RuntimeError(f"{partner}: no {var} in env or ~/{env_file}")
    t0 = time.time()
    r = requests.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"},
                      json={"model": model, "messages": messages, **params}, timeout=timeout)
    dt = round(time.time() - t0, 2)
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"raw": r.text[:500]}
    usage = body.get("usage") or {}
    log(partner, "chat/completions", model=model, tag=tag, status=r.status_code, s=dt,
        prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
        cost=usage.get("cost"))
    if r.status_code != 200:
        raise RuntimeError(f"{partner} {model}: HTTP {r.status_code}")
    return body


def firecrawl(path: str, payload: dict, *, tag: str = "", timeout: float = 120) -> dict:
    env_file, var, base = FIRECRAWL
    key = load_key(env_file, var)
    if not key:
        raise RuntimeError(f"firecrawl: no {var} in env or ~/{env_file}")
    t0 = time.time()
    r = requests.post(f"{base}/{path}", headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=timeout)
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"raw": r.text[:500]}
    log("firecrawl", path, tag=tag, status=r.status_code, s=round(time.time() - t0, 2),
        credits=body.get("creditsUsed"))
    if r.status_code != 200:
        raise RuntimeError(f"firecrawl {path}: HTTP {r.status_code} {str(body)[:300]}")
    return body


def whitecircle_check(environment_id: str, messages: list[dict], *, region: str = "us", tag: str = ""):
    """Check a conversation against the environment's policies, the call Halo's whitecircle reward term makes
    (SDK events.check_many, one fresh external_session_id). Messages are OpenAI-shaped; tool calls and outputs
    become `tool` events as in halo/rewards/scorers/whitecircle.py:conversation_events."""
    import uuid
    from whitecircle import WhiteCircle
    from whitecircle.types import Event
    key = load_key(*WHITECIRCLE[:2])
    if not key:
        raise RuntimeError("whitecircle: no WHITECIRCLE_API_KEY in env or ~/" + WHITECIRCLE[0])
    events = []
    for m in messages:
        if m["role"] == "tool":
            items = [{"type": "tool", "name": m.get("name"), "call_id": m.get("tool_call_id"), "output": m["content"]}]
        else:
            items = [{"type": "message", "role": m["role"], "content": m["content"]}] if m.get("content") else []
        for c in m.get("tool_calls") or []:
            items.append({"type": "tool", "name": c["function"]["name"], "call_id": c.get("id"),
                          "arguments": c["function"]["arguments"]})
        events += [Event(**it, event_id=f"e{len(events) + j}") for j, it in enumerate(items)]
    client = WhiteCircle(api_key=key, region=region)
    t0 = time.time()
    ok = False
    try:
        result = client.events.check_many(events[:50], environment_id=environment_id,
                                          external_session_id=str(uuid.uuid4()))
        ok = True
        return result
    finally:
        log("whitecircle", "api/events", tag=tag, ok=ok, s=round(time.time() - t0, 2), n_events=len(events))
        client.close()


_MODEL_CACHE: dict[str, list[str]] = {}


def list_models(partner: str) -> list[str]:
    """Model ids served by an OpenAI-compatible partner (GET /models), cached per process."""
    if partner not in _MODEL_CACHE:
        env_file, var, base = CHAT[partner]
        key = load_key(env_file, var)
        if not key:
            raise RuntimeError(f"{partner}: no {var} in env or ~/{env_file}")
        r = requests.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"}, timeout=60)
        r.raise_for_status()
        _MODEL_CACHE[partner] = sorted(m["id"] for m in r.json().get("data", []))
    return _MODEL_CACHE[partner]


def resolve_model(partner: str, preferred: list[str]) -> str:
    """The first of ``preferred`` the partner serves; an id may end in '*' to match a prefix (newest-sorting last)."""
    served = list_models(partner)
    for want in preferred:
        if want.endswith("*"):
            hits = [m for m in served if m.lower().startswith(want[:-1].lower())]
            if hits:
                return hits[-1]
        elif want in served:
            return want
    raise RuntimeError(f"{partner}: none of {preferred} is served; first ids: {served[:20]}")
