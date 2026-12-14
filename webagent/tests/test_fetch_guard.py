"""fetch never caches bot walls or error pages; it raises WebUnavailable and a later replay still misses."""

import pytest

from webagent import web_tools as W

URL = "https://pypi.org/project/httpx/0.29.0"


@pytest.fixture()
def auto(tmp_path, monkeypatch):
    monkeypatch.setenv("WEBAGENT_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("WEBAGENT_WEB_MODE", "auto")
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    return monkeypatch


@pytest.mark.parametrize("page", [
    {"title": "", "markdown": "Client Challenge \n\n A required part of this site couldn't load.", "status": 200},
    {"title": "Just a moment...", "markdown": "Enable JavaScript and cookies to continue", "status": 200},
    {"title": "Attention Required! | Cloudflare", "markdown": "Sorry, you have been blocked", "status": 200},
    {"title": "Not found", "markdown": "This page does not exist.", "status": 404},
])
def test_blocked_page_raises_and_is_not_cached(auto, page):
    auto.setattr(W, "_keyless_fetch", lambda url: page)
    with pytest.raises(W.WebUnavailable, match="page unavailable"):
        W.fetch(URL)
    assert W.cache_get("page", W.normalize_url(URL)) is None


def test_real_page_is_cached(auto):
    page = {"title": "httpx", "markdown": "httpx 0.29.0\n\nReleased: Nov 26, 2026", "status": 200}
    auto.setattr(W, "_keyless_fetch", lambda url: page)
    assert W.fetch(URL)["markdown"].endswith("Nov 26, 2026")
    assert W.cache_get("page", W.normalize_url(URL))["markdown"] == page["markdown"]


def test_marker_deep_in_page_is_content(auto):
    body = "x" * 500 + " this article explains what a captcha is"
    auto.setattr(W, "_keyless_fetch", lambda url: {"title": "CAPTCHA history", "markdown": body, "status": 200})
    with pytest.raises(W.WebUnavailable):  # title says captcha: still treated as a wall (conservative)
        W.fetch(URL)
    auto.setattr(W, "_keyless_fetch", lambda url: {"title": "History", "markdown": body, "status": 200})
    assert W.fetch(URL)["markdown"] == body
