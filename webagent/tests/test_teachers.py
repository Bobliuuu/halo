"""Teacher runs: the partner key goes to the child through VLLM_API_KEY only, never argv; web mode is auto."""

from pathlib import Path

from webagent.data import partners as P
from webagent.data import teachers as T


def test_key_in_env_not_argv(monkeypatch):
    monkeypatch.setenv("NEBIUS_API_KEY", "sk-secret-123")
    monkeypatch.setenv("OPENAI_API_KEY", "other")
    env = T.child_env("nebius")
    assert env["VLLM_API_KEY"] == "sk-secret-123" and "OPENAI_API_KEY" not in env
    assert env["WEBAGENT_WEB_MODE"] == "auto"
    cmd = T.command("rows.jsonl", Path("o/x.jsonl"), "nebius", "m", 4, 8)
    assert not any("sk-secret" in c for c in cmd)
    assert cmd[cmd.index("--base_url") + 1] == P.CHAT["nebius"][2]
    assert cmd[cmd.index("--context_fields") + 1:cmd.index("--context_fields") + 3] == ["aliases", "injection"]


def test_slug():
    assert T.slug("deepseek-ai/DeepSeek-V4.1") == "deepseek-ai-DeepSeek-V4.1"
