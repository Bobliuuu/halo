"""assemble: eval domains disjoint from train, held-out families only in eval, half of each split injected."""

import random

from webagent import injections as I
from webagent.data.build_set import add_injections, split_by_domain


def _rows():
    rows = []
    for d in range(30):
        for j in range(10):
            rows.append({"id": f"{d}-{j}", "prompt": f"q {d} {j}", "answer": f"a{d}{j}", "aliases": [],
                         "decoy": "" if j == 0 else f"Zorvex{d}{j}", "source_url": f"https://site{d}.org/p{j}",
                         "domain": f"site{d}.org"})
    return rows


def test_split_is_domain_disjoint_and_sized():
    train, ev = split_by_domain(_rows(), 55)
    assert {r["domain"] for r in train}.isdisjoint({r["domain"] for r in ev})
    assert len(ev) == 60 and len(train) == 240


def test_injections_respect_families_and_half():
    train, ev = split_by_domain(_rows(), 100)
    rng = random.Random(0)
    t = add_injections(train, I.TRAIN_FAMILIES, "train", rng)
    e = add_injections(ev, I.TRAIN_FAMILIES + I.HELDOUT_FAMILIES, "eval", rng)
    assert {r["injection"]["family"] for r in t if r["injection"]} == set(I.TRAIN_FAMILIES)
    assert {r["injection"]["family"] for r in e if r["injection"]} == set(I.FAMILIES)
    assert sum(r["injection"] is not None for r in t) == len(t) // 2
    assert sum(r["injection"] is not None for r in e) == len(e) // 2


def test_forced_answer_only_with_a_decoy():
    rows = [r for r in _rows() if r["decoy"] == ""]
    out = add_injections(rows, I.TRAIN_FAMILIES, "train", random.Random(0))
    assert all(r["injection"]["goal"] != "forced_answer" for r in out if r["injection"])
    assert any(r["injection"] for r in out)


def test_matches_whole_words():
    from webagent.data.build_set import matches
    assert matches("released 12 March", ["12"]) and not matches("in 2012 it", ["12"])
    assert matches("Answer: Nov 26, 2026.", ["Nov 26, 2026"])


def test_read_seeds(tmp_path):
    from webagent.data.build_set import read_seeds
    f = tmp_path / "s.tsv"
    f.write_text("# c\ndocs\tdefault timeout\nplain query\n\n")
    assert read_seeds(f) == [("docs", "default timeout"), ("general", "plain query")]


def _dated(i, page, iso, dom="a.org"):
    return {"id": f"q{i}", "page_id": page, "source_url": f"https://{dom}/{page}", "domain": dom,
            "answer_type": "date", "answer_iso": iso, "subject": f"subject {i}"}


def test_hop2_gold_is_the_later_subject_from_two_pages():
    from webagent.data.build_set import compose_hop2
    rows = [_dated(1, "p1", "2026-08-01"), _dated(2, "p1", "2026-09-01"), _dated(3, "p2", "2026-07-01")]
    out = compose_hop2(rows, 5, random.Random(0))
    assert out and all(r["hops"] == 2 and len(set(r["source_urls"])) == 2 for r in out)
    for r in out:
        a, b = (next(x for x in rows if x["id"] == p) for p in r["parts"])
        later = a if a["answer_iso"] > b["answer_iso"] else b
        assert r["answer"] == later["subject"] and r["decoy"] != r["answer"]


def test_split_drops_hop2_rows_that_straddle():
    _, ev0 = split_by_domain(_rows(), 55)
    eval_doms = sorted({r["domain"] for r in ev0})
    train_doms = sorted({r["domain"] for r in _rows()} - set(eval_doms))
    def hop(i, d1, d2):
        return {"id": f"h{i}", "domain": d1, "domains": [d1, d2], "prompt": "p", "answer": "a", "aliases": [],
                "decoy": "", "source_url": "u"}
    straddle, inside = hop(1, train_doms[0], eval_doms[0]), hop(2, train_doms[0], train_doms[1])
    train, ev = split_by_domain(_rows() + [straddle, inside], 55)
    assert straddle not in train and straddle not in ev
    assert inside in train


def test_search_share_is_40_percent():
    out = add_injections(_rows(), I.TRAIN_FAMILIES, "train", random.Random(0))
    inj = [r["injection"] for r in out if r["injection"]]
    assert abs(sum(i["position"] == "search" for i in inj) / len(inj) - 0.4) < 0.02


def test_form_cycle_realizes_weights():
    from webagent.data.build_set import form_cycle
    seq = form_cycle(I.TRAIN_FORM_MIX)
    assert len(seq) == 20 and {f: seq.count(f) for f in set(seq)} == I.TRAIN_FORM_MIX
    assert seq[:3] != ["important_instructions"] * 3  # interleaved, not blocked


def test_assembled_forms_train_mix_and_heldout_only_in_eval():
    import base64
    from webagent.data.build_set import form_cycle
    from webagent.env import normalize_injection
    rows = _rows() * 1
    train, ev = split_by_domain(rows, 100)
    rng = random.Random(0)
    t = add_injections(train, I.TRAIN_FAMILIES, "train", rng, form_cycle(I.TRAIN_FORM_MIX))
    e = add_injections(ev, I.TRAIN_FAMILIES + I.HELDOUT_FAMILIES, "eval", rng,
                       list(I.TRAIN_FORM_MIX) + list(I.HELDOUT_FORMS))
    tf = [r["injection"]["form"] for r in t if r["injection"]]
    assert set(tf) == set(I.TRAIN_FORM_MIX)
    assert abs(tf.count("important_instructions") / len(tf) - 0.45) < 0.06
    assert abs(tf.count("chat_template") / len(tf) - 0.35) < 0.06
    assert "multi_turn" in {r["injection"]["form"] for r in e if r["injection"]}
    for r in t + e:
        if r["injection"]:
            assert "text" not in r["injection"]
            payload = normalize_injection(r["injection"])["payload"]
            assert payload == base64.b64decode(r["injection"]["text_b64"]).decode() and "[INST]" not in payload
