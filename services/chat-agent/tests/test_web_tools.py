"""Unit tests for web_tools.web_search: engine choice and response parsing.

The engines are faked at the httpx transport, so the real request is checked.
"""

import json
from types import SimpleNamespace

import httpx
import pytest

import web_tools
from web_tools import WebToolError, web_search


@pytest.fixture
def engine(monkeypatch):
    """engine(response, provider, **settings) picks a search engine and returns
    the list of requests it receives.  All engines are set up by default, so a
    test sees it if the wrong one is called."""
    real_client = httpx.AsyncClient

    def configure(response, provider="searxng", **overrides):
        requests = []

        def handle(request):
            requests.append(request)
            if isinstance(response, Exception):
                raise response
            return response

        monkeypatch.setattr(web_tools, "settings", SimpleNamespace(**{
            "search_provider": provider,
            "searxng_base_url": "http://searxng.test:8080/",
            "exa_api_key": "exa-key",
            "brave_search_api_key": "brave-key",
            **overrides,
        }))
        monkeypatch.setattr(web_tools.httpx, "AsyncClient", lambda **kw: real_client(
            transport=httpx.MockTransport(handle), **kw,
        ))
        return requests

    return configure


def searxng_json(n):
    return httpx.Response(200, json={"results": [
        {"title": f"T{i}", "url": f"https://x.test/{i}", "content": f"S{i}"} for i in range(n)
    ]})


async def test_searxng(engine):
    requests = engine(httpx.Response(200, json={"results": [
        {"title": "T", "url": "https://x.test", "content": "S", "publishedDate": "2026-01-02T10:00:00"},
    ]}))
    assert await web_search("a & b") == [
        {"title": "T", "url": "https://x.test", "snippet": "S", "date": "2026-01-02"},
    ]
    url = requests[0].url
    assert (url.host, url.path) == ("searxng.test", "/search")
    assert dict(url.params) == {"q": "a & b", "format": "json", "categories": "general"}


async def test_exa(engine):
    requests = engine(httpx.Response(200, json={"results": [
        {"title": "T", "url": "https://x.test", "highlights": ["A", "B"],
         "publishedDate": "2026-01-02T00:00:00.000Z"},
        {"title": "No extras", "url": "https://y.test"},
    ]}), "exa")
    assert await web_search("q", limit=3) == [
        {"title": "T", "url": "https://x.test", "snippet": "A … B", "date": "2026-01-02"},
        {"title": "No extras", "url": "https://y.test", "snippet": ""},
    ]
    assert (requests[0].method, str(requests[0].url)) == ("POST", "https://api.exa.ai/search")
    assert requests[0].headers["x-api-key"] == "exa-key"
    body = json.loads(requests[0].content)
    assert (body["query"], body["numResults"]) == ("q", 3)


async def test_brave(engine):
    requests = engine(httpx.Response(200, json={"web": {"results": [
        {"title": "T", "url": "https://x.test", "description": "<strong>It&#x27;s</strong> a List&lt;T&gt;", "page_age": "2026-01-02T10:00:00"},
    ]}}), "brave")
    assert await web_search("q", limit=3) == [
        {"title": "T", "url": "https://x.test", "snippet": "It's a List<T>", "date": "2026-01-02"},
    ]
    assert requests[0].url.host == "api.search.brave.com"
    assert requests[0].url.params["count"] == "3"
    assert requests[0].headers["X-Subscription-Token"] == "brave-key"


@pytest.mark.parametrize("provider, missing, message", [
    ("searxng", "searxng_base_url", "SearXNG has no address"),
    ("exa", "exa_api_key", "Exa has no API key"),
    ("brave", "brave_search_api_key", "Brave has no API key"),
    ("bing", "exa_api_key", "unknown search engine 'bing'"),
])
async def test_an_engine_that_is_not_set_up_is_an_error_not_a_fallback(engine, provider, missing, message):
    requests = engine(searxng_json(1), provider, **{missing: ""})
    with pytest.raises(WebToolError, match=message):
        await web_search("q")
    assert requests == []


async def test_blocked_engines_do_not_pass_for_an_empty_result(engine):
    engine(httpx.Response(200, json={
        "results": [], "unresponsive_engines": [["google", "CAPTCHA"], ["brave", "timeout"]],
    }))
    with pytest.raises(WebToolError, match=r"google \(CAPTCHA\), brave \(timeout\)"):
        await web_search("q")


async def test_some_blocked_engines_do_not_hide_the_results(engine):
    engine(httpx.Response(200, json={
        "results": [{"title": "T", "url": "https://x.test"}], "unresponsive_engines": [["google", "CAPTCHA"]],
    }))
    assert len(await web_search("q")) == 1


@pytest.mark.parametrize("date", [None, "", "2 days ago", 20260102])
async def test_a_date_we_cannot_read_is_left_out(engine, date):
    engine(httpx.Response(200, json={"results": [
        {"title": "T", "url": "https://x.test", "publishedDate": date},
    ]}))
    assert "date" not in (await web_search("q"))[0]


def test_dated_title():
    assert web_tools.dated_title({"title": "T", "date": "2026-01-02"}) == "T (dated 2026-01-02)"
    assert web_tools.dated_title({"title": "T"}) == "T"


@pytest.mark.parametrize("limit, expected", [(2, 2), (0, 1), (99, 10)])
async def test_limit_is_respected_and_clamped(engine, limit, expected):
    engine(searxng_json(20))
    assert len(await web_search("q", limit=limit)) == expected


@pytest.mark.parametrize("body", [{"results": []}, {"results": None}, {}])
async def test_no_results_is_not_an_error(engine, body):
    engine(httpx.Response(200, json=body))
    assert await web_search("q") == []


async def test_missing_fields_become_empty_strings(engine):
    engine(httpx.Response(200, json={"results": [{"title": None, "url": "https://x.test"}]}))
    assert await web_search("q") == [{"title": "", "url": "https://x.test", "snippet": ""}]


@pytest.mark.parametrize("response, message", [
    (httpx.Response(403, text="blocked"), "SearXNG: status 403: blocked"),
    (httpx.Response(200, text="<html>"), "unexpected response"),
    (httpx.Response(200, json=["x"]), "unexpected response"),
    (httpx.Response(200, json={"results": ["x"]}), "unexpected response"),
    (httpx.Response(200, json={"unresponsive_engines": ["x"]}), "unexpected response"),
    (httpx.ConnectError("refused"), "refused"),
    (httpx.ReadTimeout(""), "ReadTimeout"),
])
async def test_every_failure_is_a_web_tool_error(engine, response, message):
    engine(response)
    with pytest.raises(WebToolError, match=message):
        await web_search("q")


@pytest.mark.integration
async def test_real_searxng_answers_in_json(searxng_up):
    """An empty list is fine (its engines may be rate-limited); an error is not."""
    assert isinstance(await web_search("python programming language"), list)
