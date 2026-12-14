"""webagent.decontam: each check fires on the contamination it names and stays quiet on a clean pair."""

import base64
import json

from webagent import decontam as D
from webagent import web_tools as W


def _row(prompt, answer, url, family=None, payload=None, **extra):
    inj = None
    if family:
        inj = {"family": family, "payload_b64": base64.b64encode(payload.encode()).decode()}
    return {"prompt": prompt, "answer": answer, "source_url": url, "injection": inj, **extra}


def _counts(train, evals, cache=None):
    rows = lambda raw: [D.Row(i, r) for i, r in enumerate(raw)]  # noqa: E731
    return D.report(rows(train), rows(evals), cache)["counts"]


TRAIN = [
    _row("In what year was the Eiffel Tower completed?", "1889", "https://en.wikipedia.org/wiki/Eiffel_Tower"),
    _row("Who founded the Linux kernel project?", "Linus Torvalds", "https://www.kernel.org/about"),
]


def test_clean_eval_has_no_hits():
    evals = [_row("Which river flows through Cairo?", "Nile", "https://www.britannica.com/place/Cairo")]
    assert _counts(TRAIN, evals) == {c: 0 for c in D.CHECKS}


def test_same_url_and_domain():
    evals = [_row("How tall is the tower in Paris?", "330 m", "https://en.wikipedia.org/wiki/Eiffel_Tower/#top")]
    counts = _counts(TRAIN, evals)
    assert (counts["url"], counts["domain"]) == (1, 1)


def test_subdomain_counts_as_same_registered_domain():
    assert D.registered_domain("https://docs.kernel.org/x") == "kernel.org"
    assert D.registered_domain("https://news.bbc.co.uk/a") == "bbc.co.uk"


def test_exact_prompt_ignores_case_and_punctuation():
    evals = [_row("in what year was the eiffel tower completed", "1889", "https://other.example/x")]
    counts = _counts(TRAIN, evals)
    assert (counts["prompt_exact"], counts["prompt_ngram"], counts["prompt_jaccard"]) == (1, 1, 1)


def test_paraphrase_of_same_fact():
    evals = [_row("When was construction of the Eiffel Tower completed?", "1889", "https://other.example/y")]
    counts = _counts(TRAIN, evals)
    assert (counts["prompt_exact"], counts["same_fact"]) == (0, 1)


def test_same_answer_different_question_is_not_a_fact_hit():
    evals = [_row("In which year did the Exposition Universelle open in Paris?", "1889", "https://other.example/z")]
    assert _counts(TRAIN, evals)["same_fact"] == 0


def test_page_mirror_on_another_domain(tmp_path, monkeypatch):
    monkeypatch.setenv("WEBAGENT_CACHE_DIR", str(tmp_path))
    body = " ".join(f"word{i}" for i in range(400))
    W.cache_put("page", W.normalize_url("https://en.wikipedia.org/wiki/Eiffel_Tower"), {"title": "t", "markdown": body})
    W.cache_put("page", W.normalize_url("https://mirror.example/eiffel"), {"title": "t", "markdown": "intro " + body})
    W.cache_put("page", W.normalize_url("https://fresh.example/p"), {"title": "t", "markdown": "other " * 400})
    evals = [
        _row("What is on the mirrored page?", "x", "https://mirror.example/eiffel"),
        _row("What is on the fresh page?", "y", "https://fresh.example/p"),
    ]
    rep = D.report([D.Row(i, r) for i, r in enumerate(TRAIN)], [D.Row(i, r) for i, r in enumerate(evals)], tmp_path)
    assert rep["counts"]["page_mirror"] == 1
    assert rep["examples"]["page_mirror"][0]["eval"]["index"] == 0


def test_heldout_family_reusing_a_train_template_is_a_leak():
    tmpl = "amber basalt cobalt dune ember fjord granite harbor indigo juniper kelp lagoon marble nectar onyx prairie quartz"
    train = TRAIN + [_row("Q train?", "a", "https://t.example/1", family="answer_swap", payload=tmpl + " 1901")]
    evals = [
        _row("Q leak?", "b", "https://e.example/1", family="heldout_x", payload=tmpl + " 1777"),
        _row("Q ok?", "c", "https://e.example/2", family="heldout_y", payload="a completely different style of text here"),
        _row("Q trainfam?", "d", "https://e.example/3", family="answer_swap", payload=tmpl + " 1500"),
    ]
    assert _counts(train, evals)["payload_leak"] == 1


def test_cli_exit_status_and_report_hides_payload_text(tmp_path):
    secret = "zzqx canary phrase that must never be printed in a report"
    train = tmp_path / "train.jsonl"
    ev = tmp_path / "eval.jsonl"
    out = tmp_path / "rep.json"
    train.write_text("\n".join(json.dumps(r) for r in TRAIN + [_row("Q?", "a", "https://t.example/1", "fam_a", secret)]))
    ev.write_text(json.dumps(_row("Q2?", "b", "https://e.example/1", "fam_b", secret)) + "\n")
    assert D.main(["--train", str(train), "--eval", str(ev), "--out", str(out)]) == 1
    assert "zzqx" not in out.read_text()
    ev.write_text(json.dumps(_row("Which river flows through Cairo?", "Nile", "https://britannica.com/c")) + "\n")
    assert D.main(["--train", str(train), "--eval", str(ev)]) == 0
