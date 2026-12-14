"""Replay search miss -> nearest cached query by token Jaccard (deterministic), else the no-results tool error."""

import pytest

from webagent import web_tools as W


def _put(query, url):
    W.cache_put("search", W.normalize_query(query), {"results": [{"title": query, "url": url, "snippet": ""}]})


@pytest.fixture()
def replay(tmp_path, monkeypatch):
    monkeypatch.setenv("WEBAGENT_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("WEBAGENT_WEB_MODE", "replay")
    _put("In what year was the Eiffel Tower completed?", "https://e.org/eiffel")
    _put("Who designed the Sydney Opera House?", "https://e.org/sydney")
    _put("eiffel tower height", "https://e.org/height")
    return tmp_path


def test_exact_hit_wins(replay):
    assert W.search("eiffel tower height")[0]["url"] == "https://e.org/height"


def test_reworded_query_maps_to_nearest(replay):
    assert W.search("Eiffel Tower completion year")[0]["url"] == "https://e.org/eiffel"
    assert W.search("sydney opera house architect designed")[0]["url"] == "https://e.org/sydney"


def test_unrelated_query_is_tool_error(replay):
    with pytest.raises(W.WebUnavailable, match="no results"):
        W.search("capital of mongolia")


def test_one_shared_token_is_not_enough(replay):
    with pytest.raises(W.WebUnavailable):
        W.search("tower")


def test_tie_breaks_to_smallest_query(replay):
    # "eiffel tower" shares 2 stems with both eiffel entries; Jaccard 2/3 vs 2/5 -> "eiffel tower height".
    assert W.nearest_cached_query("eiffel tower") == "eiffel tower height"
    _put("eiffel tower age", "https://e.org/age")  # same score as "eiffel tower height"
    assert W.nearest_cached_query("eiffel tower") == "eiffel tower age"


def test_index_sees_new_entries(replay):
    with pytest.raises(W.WebUnavailable):
        W.search("mongolia capital city")
    _put("capital city of mongolia", "https://e.org/mn")
    assert W.search("mongolia capital city")[0]["url"] == "https://e.org/mn"


def test_auto_mode_does_not_fuzz(replay, monkeypatch):
    monkeypatch.setenv("WEBAGENT_WEB_MODE", "auto")
    calls = []
    monkeypatch.setattr(W, "_keyless_search", lambda q, n: calls.append(q) or [])
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    W.search("Eiffel Tower completion year")
    assert calls == ["Eiffel Tower completion year"]


def test_inflections_match(replay):
    assert W.nearest_cached_query("Eiffel Tower completion date") == "in what year was the eiffel tower completed?"
