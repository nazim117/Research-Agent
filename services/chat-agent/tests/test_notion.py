# Notion as a source: signing in, the read-only rule, the agent's two tools and
# the switch per project.  Runs against a real MCP server (notion_stand_in.py).

import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import pytest_asyncio
from fastapi.testclient import TestClient

import agent
import main
import notion
from agent import ToolError
from connections import (
    Connection,
    ConnectionFailed,
    NotConnected,
    ProjectConnections,
    token_store,
)
from llm import LLMResult, TokenUsage
from tests.notion_stand_in import BUDGET_ID, PLAN_ID, running_stand_in

PLAN_URL = f"https://app.notion.com/p/{PLAN_ID}"
BUDGET_URL = f"https://app.notion.com/p/{BUDGET_ID}"


@pytest.fixture
def server():
    with running_stand_in() as stand_in:
        yield stand_in


def make_connection(server, tmp_path) -> Connection:
    return Connection(
        "notion", server.url, notion.READ_TOOLS, token_store(str(tmp_path / "chat.db")),
        "http://localhost:8090/connections/notion/{issuer_hash}/callback",
    )


@pytest.fixture
def connection(server, tmp_path):
    return make_connection(server, tmp_path)


async def approve(url: str) -> str:
    """What the browser does: open the URL, and get sent back to this one."""
    async with httpx.AsyncClient() as browser:
        return (await browser.get(url)).headers["location"]


@pytest_asyncio.fixture
async def connected(connection):
    await connection.finish(await approve(await connection.start("browser-1")), "browser-1")
    return connection


# ─── Signing in ───────────────────────────────────────────────────────────────

async def test_signing_in_and_out(connection, server, tmp_path):
    assert (await connection.status()).state == "not_connected"
    with pytest.raises(NotConnected, match="Settings > Notion"):
        await connection.call("notion-search", {"query": "plan"})

    back = await approve(await connection.start("browser-1"))
    assert back.startswith("http://localhost:8090/connections/notion/")
    await connection.finish(back, "browser-1")
    status = await connection.status()
    assert (status.state, status.workspace) == ("connected", "Ana's Notion")

    # After a restart it is still connected.
    again = make_connection(server, tmp_path)
    assert (await again.call("notion-search", {"query": "plan"}))["results"][0]["title"] == "Launch plan"

    await again.disconnect()
    assert (await connection.status()).state == "not_connected"


async def test_only_the_browser_that_started_can_finish(connection):
    back = await approve(await connection.start("browser-1"))
    with pytest.raises(ConnectionFailed):
        await connection.finish(back, "somebody-else")
    assert (await connection.status()).state == "not_connected"


async def test_an_expired_token_is_refreshed(connected, server):
    server.access.clear()   # the server no longer takes the access token
    assert (await connected.call("notion-search", {"query": "plan"}))["results"]
    assert server.token_requests == ["authorization_code", "refresh_token"]
    status = await connected.status()
    assert status.state == "connected"
    # Notion sends the workspace's name only the first time.
    assert status.workspace == "Ana's Notion"


async def test_access_taken_away_in_notion_asks_to_connect_again(connected, server):
    server.access.clear()
    server.refresh.clear()
    with pytest.raises(NotConnected, match="connect it again"):
        await connected.call("notion-search", {"query": "plan"})
    assert (await connected.status()).state == "expired"


async def test_a_server_that_is_down_is_a_clear_error(tmp_path):
    with running_stand_in() as server:
        connection = make_connection(server, tmp_path)
        await connection.finish(await approve(await connection.start("b")), "b")
    with pytest.raises(ConnectionFailed, match="could not be reached"):
        await connection.call("notion-search", {"query": "plan"})


async def test_tools_that_write_are_refused(connected, server):
    with pytest.raises(ValueError, match="not an allowed tool"):
        await connected.call("notion-update-page", {"id": PLAN_ID})
    assert server.calls == []


# ─── The agent's tools ────────────────────────────────────────────────────────

def tools_of(connection, question="", page_chars=12_000):
    return {t.name: t.run for t in notion.notion_tools(connection, question, page_chars)}


async def test_search_then_read_then_follow_a_link(connected):
    tools = tools_of(connected)
    [hit] = await tools["search_notion"]({"query": "launch plan"})
    assert hit.source == PLAN_URL
    assert hit.text == "Launch plan (in Work, last edited 2026-12-25)\nAbout the Launch plan"

    with pytest.raises(ToolError, match="not known yet"):
        await tools["read_notion_page"]({"page": BUDGET_URL})

    [page] = await tools["read_notion_page"]({"page": hit.source})
    assert page.source == PLAN_URL
    assert page.text == (
        "Launch plan (last edited 2026-12-25)\n## Date\nThe launch is on 14 March.\nIt moved from February.\n"
        f"See [Launch budget]({BUDGET_URL})."
    )
    # The plan links to it, so now it may be read.
    [budget] = await tools["read_notion_page"]({"page": BUDGET_URL})
    assert budget.text.endswith("The budget is 4,000 euros & it is approved.")


async def test_a_page_the_user_linked_to_can_be_read_at_once(connected):
    tools = tools_of(connected, f"What does https://www.notion.so/Launch-plan-{PLAN_ID}?v={BUDGET_ID} say?")
    [page] = await tools["read_notion_page"]({"page": f"https://www.notion.so/Launch-plan-{PLAN_ID}?v={BUDGET_ID}"})
    assert "14 March" in page.text


async def test_a_long_page_comes_in_parts_from_one_request():
    connection = AsyncMock()
    connection.call.return_value = {
        "title": "Log", "url": PLAN_URL, "text": f"<content>\n{'x' * 1400}\n{'y' * 1400}\n</content>",
    }
    read = tools_of(connection, PLAN_URL, page_chars=1500)["read_notion_page"]
    [first] = await read({"page": PLAN_URL})
    [second] = await read({"page": PLAN_URL, "part": 2})
    assert "part\": 2" in first.note and second.text == "Log\n" + "y" * 1400
    assert connection.call.await_count == 1


async def test_errors_reach_the_model_as_tool_errors(connected):
    with pytest.raises(ToolError, match="object_not_found"):
        missing = "0" * 32
        await tools_of(connected, missing)["read_notion_page"]({"page": missing})
    with pytest.raises(ToolError, match="non-empty"):
        await tools_of(connected)["search_notion"]({})


def test_a_database_row_keeps_its_properties():
    text = '<properties>\n{"Name":"Fix login","Status":"Done"}\n</properties>\n<content>\nBody\n</content>'
    assert notion.page_markdown(text) == 'Properties: {"Name":"Fix login","Status":"Done"}\nBody'


async def test_a_result_that_is_no_web_address_is_dropped():
    connection = AsyncMock()
    connection.call.return_value = {"results": [{"title": "T", "url": "javascript:alert(1)"}, "junk"]}
    assert await tools_of(connection)["search_notion"]({"query": "t"}) == []


# ─── The switch per project, and the routes ───────────────────────────────────

@pytest_asyncio.fixture
async def switches(tmp_path):
    store = ProjectConnections(str(tmp_path / "chat.db"))
    await store.init()
    return store


async def test_notion_is_off_until_turned_on_for_that_project(switches):
    assert not await switches.enabled("p1", "notion")
    await switches.set_enabled("p1", "notion", True)
    await switches.set_enabled("p1", "notion", True)
    assert await switches.enabled("p1", "notion")
    assert not await switches.enabled("p2", "notion")
    await switches.set_enabled("p2", "notion", True)
    await switches.delete_by_project("p1")
    assert not await switches.enabled("p1", "notion") and await switches.enabled("p2", "notion")
    await switches.delete_by_connection("notion")
    assert not await switches.enabled("p2", "notion")


@pytest.fixture
def client(connection, switches):
    with (
        patch.object(main, "notion_connection", connection),
        patch.object(main, "project_connections", switches),
        patch.object(main, "_require_project", AsyncMock()),
    ):
        # The address the callback has; the cookie must reach it.
        yield TestClient(main.app, base_url="http://localhost:8090")


def test_connect_from_the_dashboard(client):
    assert client.get("/connections/notion").json() == {"state": "not_connected", "workspace": None}
    url = client.post("/connections/notion/connect").json()["url"]
    back = httpx.get(url).headers["location"]

    other = TestClient(main.app, base_url="http://localhost:8090")   # has no cookie
    assert other.get(back).status_code == 400

    # The failed try doesn't end the sign-in of the right browser.
    page = client.get(back)
    assert page.status_code == 200 and "Notion is connected" in page.text
    assert client.get("/connections/notion").json() == {"state": "connected", "workspace": "Ana's Notion"}

    client.patch("/projects/p1/connections/notion", json={"enabled": True})
    assert client.get("/projects/p1/connections/notion").json() == {"enabled": True, "state": "connected"}
    disconnected = client.delete("/connections/notion")
    assert disconnected.status_code == 200
    assert client.get("/projects/p1/connections/notion").json() == {"enabled": False, "state": "not_connected"}


def test_saying_no_in_notion(client):
    url = client.post("/connections/notion/connect").json()["url"]
    q = httpx.URL(url).params
    page = client.get(f"{q['redirect_uri']}?error=access_denied&state={q['state']}")
    assert page.status_code == 400 and "Access was not given" in page.text


def test_a_callback_does_not_show_text_from_the_url(client):
    page = client.get("/connections/notion/x/callback?state=<script>alert(1)</script>&error=<b>x</b>")
    assert page.status_code == 400 and "<script>" not in page.text and "<b>" not in page.text


@pytest.mark.parametrize("method, path", [
    ("GET", "/connections/notion"), ("POST", "/connections/notion/connect"),
    ("DELETE", "/connections/notion"), ("PATCH", "/projects/p1/connections/notion"),
])
def test_other_sites_can_not_change_the_connection(client, method, path):
    r = client.request(method, path, headers={"Origin": "https://evil.example"}, json={"enabled": True})
    assert r.status_code == 403


async def test_chat_and_research_offer_notion_only_where_it_is_on(connected, switches):
    await switches.set_enabled("p1", "notion", True)
    with patch.object(main, "notion_connection", connected), patch.object(main, "project_connections", switches):
        assert [t.name for t in await main._connected_tools("p1", "")] == ["search_notion", "read_notion_page"]
        assert await main._connected_tools("p2", "") == []


def says(**action):
    return LLMResult(json.dumps(action), TokenUsage(10, 5, 15))


async def test_a_chat_answer_from_notion(connected, switches, server):
    await switches.set_enabled("p1", "notion", True)
    llm = AsyncMock(side_effect=[
        says(tool="search_notion", args={"query": "launch plan"}),
        says(tool="read_notion_page", args={"page": PLAN_URL}),
        says(answer="The launch is on 14 March [2]."),
    ])
    store = AsyncMock(**{"history.return_value": []})
    with (
        patch.object(main, "notion_connection", connected),
        patch.object(main, "project_connections", switches),
        patch.object(main, "_require_project", AsyncMock()),
        patch.object(main, "store", store),
        patch.object(main, "embed", AsyncMock(return_value=[0.0])),
        patch.object(main.rag, "retrieve", AsyncMock(return_value=[])),
        patch.object(main, "vstore", AsyncMock(**{"search.return_value": []})),
        patch.object(main, "document_state_store", AsyncMock(**{"get_disabled_sources.return_value": set()})),
        patch.object(main, "chat_with_usage", llm),
    ):
        reply = await main.post_chat(main.ChatRequest(project_id="p1", session_id="s", message="When is the launch?"))
    assert reply.reply == "The launch is on 14 March [2]."
    assert [c.source for c in reply.citations] == [PLAN_URL, PLAN_URL]
    assert [name for name, _ in server.calls] == ["notion-search", "notion-fetch"]
    rules = llm.await_args_list[0].args[0][0]["content"]
    assert "Notion workspace is one of their sources" in rules


def notion_search(log):
    async def run(args):
        log.append(args["query"])
        return [agent.Source(PLAN_URL, 0, "Launch plan\nThe launch is on 14 March.")]
    return agent.Tool("search_notion", "search_notion", run, must_search="the user's Notion workspace")


def documents_without_the_answer():
    return agent.Tool("search_documents", "search_documents", AsyncMock(return_value=[]))


async def ask(*replies, tools, **kwargs):
    llm = AsyncMock(side_effect=list(replies))
    result = await agent.run_agent("When is the launch?", tools, llm, agent.AgentLimits(max_steps=6), **kwargs)
    return result, llm


async def test_not_found_does_not_count_before_notion_was_searched():
    """What DeepSeek did: search the documents only, then say there is nothing."""
    log = []
    result, llm = await ask(
        says(tool="search_documents", args={"query": "launch"}),
        says(answer="Nothing about a launch in your documents."),
        says(tool="search_notion", args={"query": "launch"}),
        says(answer="On 14 March [1]."),
        tools=[documents_without_the_answer(), notion_search(log)],
    )
    assert result.answer == "On 14 March [1]." and log == ["launch"]
    told = [m["content"] for m in llm.await_args.args[0] if m["role"] == "user"]
    assert "have not searched the user's Notion workspace yet: use search_notion" in told[1]  # after the empty search
    assert "Your answer cites no source.  You have not searched" in told[2]


async def test_an_answer_from_the_documents_needs_no_notion():
    documents = agent.Tool("search_documents", "", AsyncMock(return_value=[agent.Source("a.md", 0, "14 March")]))
    log = []
    result, llm = await ask(
        says(tool="search_documents", args={"query": "launch"}), says(answer="On 14 March [1]."),
        tools=[documents, notion_search(log)],
    )
    assert result.answer == "On 14 March [1]." and log == [] and llm.await_count == 2


async def test_a_greeting_is_asked_about_notion_only_once():
    start = agent.Start([{"role": "user", "content": "hi"}], check=lambda *_: "no source")
    result, llm = await ask(says(answer="Hello!"), says(answer="Hello!"), tools=[notion_search([])], start=start)
    assert result.answer == "Hello!" and llm.await_count == 2


async def test_nothing_in_notion_either_is_an_answer():
    empty = agent.Tool("search_notion", "", AsyncMock(return_value=[]), must_search="the user's Notion workspace")
    result, llm = await ask(
        says(tool="search_notion", args={"query": "launch"}), says(answer="I could not find it."), tools=[empty],
    )
    assert result.answer == "I could not find it." and llm.await_count == 2


def test_both_prompts_name_notion_only_when_it_is_on():
    tools = [documents_without_the_answer(), notion_search([])]
    for prompt in (agent.system_prompt, main.chat_pipeline.loop_instructions):
        assert "Notion workspace is one of" in prompt(tools, 6)
        assert "Notion" not in prompt(tools[:1], 6)
