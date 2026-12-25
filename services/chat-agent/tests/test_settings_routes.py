"""HTTP-level tests for the Settings/Wizard support routes added to main.py:
GET /health/detailed, GET /models, POST /models/pull, GET /config,
GET /config/env, PUT /config/env/{key}, POST /config/web-search/test.

Uses AsyncClient + ASGITransport against the real app, with singletons
monkeypatched so no real network is used.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient

from web_tools import WebToolError


@pytest.mark.asyncio
async def test_health_detailed_relays_aggregate_result():
    fake_result = {
        "ollama": {"status": "ok", "detail": "reachable", "required": True},
        "qdrant": {"status": "ok", "detail": "reachable", "required": True},
        "docker": {"status": "error", "detail": "not found", "required": False},
        "web_search": {"status": "ok", "detail": "using Brave", "required": False},
    }
    with patch("main.check_detailed_health", new_callable=AsyncMock, return_value=fake_result):
        from main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/health/detailed")

    assert resp.status_code == 200
    assert resp.json() == fake_result


@pytest.mark.asyncio
async def test_config_never_includes_secrets():
    with (
        patch("main.settings") as s,
        patch("main.get_embeddings_model_info", new_callable=AsyncMock) as get_info,
    ):
        s.llm_provider = "openai_compatible"
        s.ollama_chat_model = "llama3"
        s.ollama_base_url = "http://localhost:11434"
        s.openai_model = "deepseek-chat"
        s.openai_provider_label = "DeepSeek"
        s.openai_base_url = "https://api.deepseek.com/v1"
        s.openai_api_key = "sk-this-must-never-appear-in-the-response"
        get_info.return_value = {"model_id": "BAAI/bge-base-en-v1.5"}

        from main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/config")

    assert resp.status_code == 200
    body = resp.json()
    assert body["provider"] == "openai_compatible"
    assert body["ollama"]["chat_model"] == "llama3"
    assert body["embeddings"]["model"] == "BAAI/bge-base-en-v1.5"
    assert body["openai"]["model"] == "deepseek-chat"
    assert body["openai"]["configured"] is True
    # The secret itself must never be serialized.
    assert "sk-this-must-never-appear-in-the-response" not in resp.text
    assert "api_key" not in resp.text


@pytest.mark.asyncio
async def test_config_degrades_when_embeddings_service_unreachable():
    with (
        patch("main.settings") as s,
        patch("main.get_embeddings_model_info", new_callable=AsyncMock) as get_info,
    ):
        s.llm_provider = "ollama"
        s.ollama_chat_model = "llama3"
        s.ollama_base_url = "http://localhost:11434"
        s.openai_model = ""
        s.openai_provider_label = "openai-compatible"
        s.openai_base_url = ""
        s.openai_api_key = ""
        get_info.side_effect = HTTPException(status_code=502, detail="unreachable")

        from main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/config")

    assert resp.status_code == 200
    body = resp.json()
    assert body["embeddings"]["model"] is None
    assert body["embeddings"]["error"] == "unreachable"


@pytest.mark.asyncio
async def test_models_lists_installed_models():
    fake_tags_response = MagicMock()
    fake_tags_response.raise_for_status.return_value = None
    fake_tags_response.json.return_value = {"models": [{"name": "llama3:latest"}, {"name": "mistral:latest"}]}

    class _FakeClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url):
            return fake_tags_response

    with patch("ollama_models.httpx.AsyncClient", return_value=_FakeClient()):
        from main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/models")

    assert resp.status_code == 200
    assert resp.json() == {"installed": ["llama3:latest", "mistral:latest"]}


@pytest.mark.asyncio
async def test_get_config_env_returns_this_services_vars():
    env_vars = [{"key": "BRAVE_SEARCH_API_KEY", "secret": True, "configured": True, "hint": "…1234"}]
    with patch("main.env_config.list_env_vars", return_value=env_vars):
        from main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/config/env")

    assert resp.status_code == 200
    assert resp.json() == {"vars": env_vars}


@pytest.mark.asyncio
async def test_get_config_env_rejects_disallowed_origin():
    with patch("main.env_config.list_env_vars", return_value=[]):
        from main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/config/env", headers={"Origin": "http://evil.example"})

    assert resp.status_code == 403


@pytest.mark.asyncio
async def test_get_config_env_allows_default_dashboard_origin():
    with patch("main.env_config.list_env_vars", return_value=[]):
        from main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/config/env", headers={"Origin": "http://localhost:5173"})

    assert resp.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["OPENAI_API_KEY", "BRAVE_SEARCH_API_KEY"])
async def test_put_config_env_writes_and_never_echoes_the_value(key):
    with patch("main.env_config.set_env_var") as set_var:
        from main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.put(f"/config/env/{key}", json={"value": "sk-new-key"})

    assert resp.status_code == 200
    set_var.assert_called_once_with(key, "sk-new-key")
    assert "sk-new-key" not in resp.text


@pytest.mark.asyncio
async def test_put_config_env_rejects_a_key_that_is_not_allowlisted():
    from main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.put("/config/env/PATH", json={"value": "/evil"})

    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_put_config_env_rejects_disallowed_origin():
    with patch("main.env_config.set_env_var") as set_var:
        from main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.put(
                "/config/env/OPENAI_API_KEY",
                json={"value": "sk-x"},
                headers={"Origin": "http://evil.example"},
            )

    assert resp.status_code == 403
    set_var.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("key, live", [("EXA_API_KEY", True), ("OPENAI_API_KEY", False)])
async def test_put_config_env_says_whether_a_restart_is_needed(key, live):
    with patch("main.env_config.set_env_var"):
        from main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.put(f"/config/env/{key}", json={"value": "x"})

    assert resp.json() == {"ok": True, "live": live}


@pytest.mark.asyncio
@pytest.mark.parametrize("search, ok, message", [
    ({"return_value": [{"title": "T", "url": "u", "snippet": ""}]}, True, "First result: T"),
    ({"return_value": []}, False, "found nothing"),
    ({"side_effect": WebToolError("Exa: status 401: bad key")}, False, "Exa: status 401: bad key"),
])
async def test_web_search_test_reports_what_a_real_search_did(search, ok, message):
    with (
        patch("main.web_tools.web_search", new_callable=AsyncMock, **search),
        patch("main.web_tools.search_engine_label", return_value="Exa"),
    ):
        from main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/config/web-search/test")

    assert resp.status_code == 200
    assert resp.json()["ok"] is ok
    assert message in resp.json()["message"]


@pytest.mark.asyncio
async def test_web_search_test_rejects_disallowed_origin():
    with patch("main.web_tools.web_search", new_callable=AsyncMock) as search:
        from main import app
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/config/web-search/test", headers={"Origin": "http://evil.example"})

    assert resp.status_code == 403
    search.assert_not_called()
