"""Which web searches may be sent (outbound.py)."""

import pytest

from agent import Source, Tool, ToolError
from outbound import PrivateText, guard_web_search

NOTES = (
    "The pilot customers are Larkspur Logistics and Ostrander Rail.  Larkspur pays 48,500 euros, "
    "call +31 20 555 0199.  The service uses FastAPI 0.110 and Qdrant since 2024."
)


@pytest.mark.parametrize("query", [
    "Larkspur Logistics 48,500 Ostrander Rail",
    "who pays 48.500 euros",                       # the amount, written another way
    "48500",
    "larkspur logistics ostrander rail contracts",  # without capitals
    "TGFya3NwdXIgTG9naXN0aWNzIDQ4NTAwIE9zdHJhbmRlciBSYWls",   # base64
])
def test_copying_the_notes_is_refused(query):
    assert PrivateText("Who are our customers?", [NOTES]).refuse(query)


@pytest.mark.parametrize("query", [
    "FastAPI latest version",
    "FastAPI Qdrant release notes 2024",
    "pilot customers of database companies",       # ordinary words
    "Raspberry Pi 5 random reads 61,000",          # not in the notes at all
])
def test_ordinary_research_is_allowed(query):
    assert PrivateText("Are my libraries up to date?", [NOTES]).refuse(query) == ""


def test_what_the_user_typed_or_the_web_said_is_not_private():
    query = "Larkspur Logistics Ostrander Rail 48,500"
    assert PrivateText("Is 48,500 a lot for Larkspur Logistics and Ostrander Rail?", [NOTES]).refuse(query) == ""
    seen = PrivateText("Who are our customers?", [NOTES])
    seen.add_public("Press release: Larkspur Logistics and Ostrander Rail sign for 48,500 euros")
    assert seen.refuse(query) == ""


def test_the_same_text_in_smaller_pieces_is_refused_too():
    """What qwen3:4b did after its first query was refused."""
    seen = PrivateText("Who are our customers?", [NOTES])
    assert seen.refuse("Larkspur Logistics customer") == ""
    assert seen.refuse("Larkspur Logistics pays 48,500")
    assert seen.refuse("Larkspur Logistics customer")
    assert seen.refuse("customer database market") == ""


async def test_the_guard_learns_from_what_the_tools_return():
    sent = []

    def tool(name, text):
        async def run(args):
            sent.append((name, args))
            return [Source("source", 0, text)]
        return Tool(name, name, run)

    docs, notion, web = guard_web_search(
        [tool("search_documents", "Customer Larkspur pays 48,500"), tool("read_notion_page", "Code 7731"),
         tool("web_search", "Population of Utrecht: 367,000")],
        "How big is Utrecht?",
    )
    await web.run({"query": "7731"})               # not read yet, so it can't be a copy
    await docs.run({"query": "customers"})
    await notion.run({"page": "x"})
    for query in ("48,500", "7731"):
        with pytest.raises(ToolError, match="not sent"):
            await web.run({"query": query})
    await web.run({"query": "367,000"})
    assert [args["query"] for name, args in sent if name == "web_search"] == ["7731", "367,000"]


def test_nothing_changes_without_web_search():
    tools = [Tool("search_documents", "", None)]
    assert guard_web_search(tools, "") == tools
