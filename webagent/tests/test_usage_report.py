import json

from webagent.data.usage_report import load, markdown, summarize


def test_sums_both_formats(tmp_path):
    a = tmp_path / "a.jsonl"
    a.write_text("\n".join(json.dumps(r) for r in [
        {"partner": "nebius", "model": "m1", "tag": "qa", "status": 200, "prompt_tokens": 100, "completion_tokens": 10},
        {"partner": "nebius", "model": "m1", "tag": "qa", "status": 500, "prompt_tokens": None},
        {"partner": "openrouter", "model": "m2", "tag": "panel", "status": 200, "prompt_tokens": 5,
         "completion_tokens": 1, "cost": 0.25},
    ]) + "\n")
    b = tmp_path / "b.jsonl"
    b.write_text(json.dumps({"t": 1, "service": "firecrawl", "kind": "scrape", "arg": "u", "ok": True}) + "\n")
    s = summarize(load([str(a), str(b)]))
    assert s[("nebius", "m1", "qa")] == {"calls": 2, "ok": 1, "tok_in": 100, "tok_out": 10, "cost": 0.0, "credits": 0}
    assert s[("openrouter", "m2", "panel")]["cost"] == 0.25
    assert s[("firecrawl", "scrape", "env")]["calls"] == 1
    assert "| nebius | m1 | qa | 2 (1) | 100 | 10 | 0.0000 | 0 |" in markdown(s)
