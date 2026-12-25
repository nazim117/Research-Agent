"""Unit tests for web_tools.web_search: backend choice and response parsing.

The backends are faked at the httpx transport, so the real request is checked.
"""

from types import SimpleNamespace

import httpx
import pytest

import web_tools
from web_tools import WebToolError, web_search

SEARXNG, BRAVE = "http://searxng.test:8080", "brave-key-1234"


@pytest.fixture
def backend(monkeypatch):
    """backend(response, searxng=..., brave=...) configures a search backend
    and returns the list of requests it receives."""
    real_client = httpx.AsyncClient

    def configure(response, searxng="", brave=""):
        requests = []

        def handle(request):
            requests.append(request)
            if isinstance(response, Exception):
                raise response
            return response

        monkeypatch.setattr(web_tools, "settings", SimpleNamespace(
            searxng_base_url=searxng, brave_search_api_key=brave,
        ))
        monkeypatch.setattr(web_tools.httpx, "AsyncClient", lambda **kw: real_client(
            transport=httpx.MockTransport(handle), **kw,
        ))
        return requests

    return configure


def searxng_json(n):
    return httpx.Response(200, json={"results": [
        {"title": f"T{i}", "url": f"https://x.test/{i}", "content": f"S{i}"} for i in range(n)
    ]})


async def test_searxng_wins_over_brave(backend):
    requests = backend(searxng_json(1), searxng=SEARXNG + "/", brave=BRAVE)
    assert await web_search("a & b") == [{"title": "T0", "url": "https://x.test/0", "snippet": "S0"}]
    url = requests[0].url
    assert (url.host, url.path) == ("searxng.test", "/search")
    assert dict(url.params) == {"q": "a & b", "format": "json", "categories": "general"}


async def test_brave_is_used_with_its_key(backend):
    requests = backend(httpx.Response(200, json={"web": {"results": [
        {"title": "T", "url": "https://x.test", "description": "D"},
    ]}}), brave=BRAVE)
    assert await web_search("q", limit=3) == [{"title": "T", "url": "https://x.test", "snippet": "D"}]
    assert requests[0].url.host == "api.search.brave.com"
    assert requests[0].url.params["count"] == "3"
    assert requests[0].headers["X-Subscription-Token"] == BRAVE


async def test_duckduckgo_is_the_last_resort(backend):
    link = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fx.test%2Fa%3Fb%3D1%2526c&amp;rut=abc"
    page = f"""<a rel="nofollow" href="{link}" class='result-link'>Fish &amp; chips</a>
        <td class='result-snippet'>
          The <b>best</b> fish &lt;3 </td>
        <a href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fy.test" class='result-link'>No snippet</a>"""
    requests = backend(httpx.Response(200, text=page))
    assert await web_search("q") == [
        {"title": "Fish & chips", "url": "https://x.test/a?b=1%26c", "snippet": "The best fish <3"},
        {"title": "No snippet", "url": "https://y.test", "snippet": ""},
    ]
    assert requests[0].url.host == "lite.duckduckgo.com"


@pytest.mark.parametrize("limit, expected", [(2, 2), (0, 1), (99, 10)])
async def test_limit_is_respected_and_clamped(backend, limit, expected):
    backend(searxng_json(20), searxng=SEARXNG)
    assert len(await web_search("q", limit=limit)) == expected


@pytest.mark.parametrize("body", [{"results": []}, {"results": None}, {}])
async def test_no_results_is_not_an_error(backend, body):
    backend(httpx.Response(200, json=body), searxng=SEARXNG)
    assert await web_search("q") == []


async def test_missing_fields_become_empty_strings(backend):
    backend(httpx.Response(200, json={"results": [{"title": None, "url": "https://x.test"}]}),
            searxng=SEARXNG)
    assert await web_search("q") == [{"title": "", "url": "https://x.test", "snippet": ""}]


@pytest.mark.parametrize("response, message", [
    (httpx.Response(403, text="blocked"), "searxng: status 403: blocked"),
    (httpx.Response(200, text="<html>"), "unexpected response"),
    (httpx.Response(200, json=["x"]), "unexpected response"),
    (httpx.ConnectError("refused"), "refused"),
    (httpx.ReadTimeout(""), "ReadTimeout"),
])
async def test_every_failure_is_a_web_tool_error(backend, response, message):
    backend(response, searxng=SEARXNG)
    with pytest.raises(WebToolError, match=message):
        await web_search("q")


async def test_a_duckduckgo_captcha_is_a_failure_not_an_empty_result(backend):
    backend(httpx.Response(202, text="are you a robot?"))
    with pytest.raises(WebToolError, match="status 202"):
        await web_search("q")


@pytest.mark.integration
async def test_real_searxng_answers_in_json(searxng_up):
    """An empty list is fine (its engines may be rate-limited); an error is not."""
    assert isinstance(await web_search("python programming language"), list)
