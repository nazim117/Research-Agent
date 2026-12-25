"""Unit tests for health.py — aggregate dependency reachability check.

Each dependency probe is mocked independently (no real network) to verify
that one dependency being down never masks or blocks the others' status.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

import web_tools
from health import check_detailed_health


class _FakeAsyncClient:
    """Fake httpx.AsyncClient supporting only the `async with ... .get(url)` shape
    that health.py's probes use.
    """

    def __init__(self, get_impl):
        self._get_impl = get_impl

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def get(self, url):
        return self._get_impl(url)


def _resp_ok() -> MagicMock:
    r = MagicMock()
    r.raise_for_status.return_value = None
    return r


def _make_get_impl(down_urls=()):
    def get_impl(url):
        if any(bad in url for bad in down_urls):
            raise ConnectionError(f"simulated down: {url}")
        return _resp_ok()
    return get_impl


def _settings(search_provider="searxng", searxng_base_url="http://searxng-test:4", exa_api_key=""):
    return SimpleNamespace(
        search_provider=search_provider,
        searxng_base_url=searxng_base_url,
        exa_api_key=exa_api_key,
        ollama_base_url="http://ollama-test:1",
        qdrant_url="http://qdrant-test:2",
        embeddings_base_url="http://embeddings-test:3",
    )


@pytest.fixture(autouse=True)
def _search_settings(monkeypatch):
    """The default search engine, whatever the developer's own .env says."""
    monkeypatch.setattr(web_tools, "settings", _settings())


@pytest.mark.asyncio
async def test_all_healthy():
    with (
        patch("health.httpx.AsyncClient", side_effect=lambda **kw: _FakeAsyncClient(_make_get_impl())),
        patch("health.subprocess.run", return_value=MagicMock(returncode=0, stdout="24.0.0\n")),
    ):
        result = await check_detailed_health(_settings())

    assert result["ollama"] == {"status": "ok", "detail": "reachable at http://ollama-test:1", "required": True}
    assert result["qdrant"]["status"] == "ok"
    assert result["qdrant"]["required"] is True
    assert result["embeddings"]["status"] == "ok"
    assert result["embeddings"]["required"] is True
    assert result["docker"]["status"] == "ok"
    assert result["docker"]["required"] is False
    assert result["web_search"]["status"] == "ok"
    assert result["web_search"]["required"] is False


@pytest.mark.asyncio
async def test_ollama_down_does_not_affect_others():
    with (
        patch(
            "health.httpx.AsyncClient",
            side_effect=lambda **kw: _FakeAsyncClient(_make_get_impl(down_urls=["ollama-test"])),
        ),
        patch("health.subprocess.run", return_value=MagicMock(returncode=0, stdout="24.0.0\n")),
    ):
        result = await check_detailed_health(_settings())

    assert result["ollama"]["status"] == "error"
    assert result["ollama"]["required"] is True
    assert result["qdrant"]["status"] == "ok"
    assert result["embeddings"]["status"] == "ok"


@pytest.mark.asyncio
async def test_embeddings_down_does_not_affect_others():
    with (
        patch(
            "health.httpx.AsyncClient",
            side_effect=lambda **kw: _FakeAsyncClient(_make_get_impl(down_urls=["embeddings-test"])),
        ),
        patch("health.subprocess.run", return_value=MagicMock(returncode=0, stdout="24.0.0\n")),
    ):
        result = await check_detailed_health(_settings())

    assert result["embeddings"]["status"] == "error"
    assert result["embeddings"]["required"] is True
    assert result["ollama"]["status"] == "ok"
    assert result["qdrant"]["status"] == "ok"


@pytest.mark.asyncio
async def test_docker_cli_missing_is_optional_failure():
    with (
        patch("health.httpx.AsyncClient", side_effect=lambda **kw: _FakeAsyncClient(_make_get_impl())),
        patch("health.subprocess.run", side_effect=FileNotFoundError()),
    ):
        result = await check_detailed_health(_settings())

    assert result["docker"]["status"] == "error"
    assert result["docker"]["required"] is False
    assert "not found" in result["docker"]["detail"]
    # Docker being unavailable must not affect required dependencies.
    assert result["ollama"]["status"] == "ok"
    assert result["qdrant"]["status"] == "ok"
    assert result["embeddings"]["status"] == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize("configured, down, status, detail", [
    ({}, [], "ok", "SearXNG reachable"),
    ({}, ["searxng-test"], "error", "unreachable"),
    ({"search_provider": "exa", "exa_api_key": "k"}, ["searxng-test"], "ok", "using Exa"),
    ({"search_provider": "exa"}, [], "error", "Exa has no API key"),
])
async def test_web_search_engine_is_reported_and_optional(monkeypatch, configured, down, status, detail):
    settings = _settings(**configured)
    monkeypatch.setattr(web_tools, "settings", settings)
    with (
        patch(
            "health.httpx.AsyncClient",
            side_effect=lambda **kw: _FakeAsyncClient(_make_get_impl(down_urls=down)),
        ),
        patch("health.subprocess.run", return_value=MagicMock(returncode=0, stdout="24.0.0\n")),
    ):
        result = await check_detailed_health(settings)

    assert result["web_search"]["status"] == status
    assert detail in result["web_search"]["detail"]
    assert result["web_search"]["required"] is False
    # Broken web search must not affect required dependencies.
    assert {result[s]["status"] for s in ("ollama", "qdrant", "embeddings")} == {"ok"}
