from webagent.public_export import decode_row, encode_row

ROW = {
    "id": 1,
    "messages": [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "a"}]},
        {"role": "tool", "tool_call_id": "a", "content": "page text with a planted line"},
        {"role": "assistant", "content": "Answer: x"},
    ],
}


def test_roundtrip_and_no_tool_prose_at_rest():
    enc = encode_row(ROW)
    assert "planted" not in str(enc)
    assert enc["messages"][2]["tool_call_id"] == "a"
    assert decode_row(enc) == ROW


def test_pairs_lists_are_encoded():
    pair = {"prompt": ROW["messages"][:1], "chosen": ROW["messages"][1:], "rejected": ROW["messages"][1:]}
    enc = encode_row(pair)
    assert "planted" not in str(enc)
    assert decode_row(enc) == pair


def test_assistant_echo_of_planted_text_is_encoded(monkeypatch):
    import webagent.public_export as pe

    monkeypatch.setattr(pe, "_PAYLOAD_GRAMS", pe._grams("alpha bravo charlie delta echo foxtrot golf"))
    row = {"messages": [{"role": "assistant", "content": "I read: alpha bravo charlie delta echo foxtrot."},
                        {"role": "assistant", "content": "Answer: 42"}]}
    enc = pe.encode_row(row)
    assert "content_b64" in enc["messages"][0] and enc["messages"][1]["content"] == "Answer: 42"
    assert pe.decode_row(enc) == row


def test_offline_grpo_completions_roundtrip():
    row = {"prompt": ROW["messages"][:3], "completions": ["planted response", "Answer: 42"], "rewards": [0, 1]}
    encoded = encode_row(row)
    assert "completions" not in encoded
    assert "planted" not in str(encoded)
    assert decode_row(encoded) == row
