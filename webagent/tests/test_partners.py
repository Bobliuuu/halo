"""resolve_model picks the first served preference; '*' matches a prefix and takes the last (newest) id."""

import pytest

from webagent.data import partners as P


@pytest.fixture()
def served(monkeypatch):
    monkeypatch.setitem(P._MODEL_CACHE, "nebius", sorted(
        ["Qwen/Qwen3-235B-A22B-Instruct-2507", "deepseek-ai/DeepSeek-V3.1", "deepseek-ai/DeepSeek-V3.2"]))


def test_exact_then_prefix(served):
    assert P.resolve_model("nebius", ["nope/x", "Qwen/Qwen3-235B-A22B-Instruct-2507"]) == "Qwen/Qwen3-235B-A22B-Instruct-2507"
    assert P.resolve_model("nebius", ["deepseek-ai/DeepSeek-V4*", "deepseek-ai/DeepSeek-V3*"]) == "deepseek-ai/DeepSeek-V3.2"


def test_none_served_raises(served):
    with pytest.raises(RuntimeError, match="none of"):
        P.resolve_model("nebius", ["meta-llama/Llama-9*"])
