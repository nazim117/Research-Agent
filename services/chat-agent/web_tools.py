# web_tools.py: the agent's own web tools, web_search and web_fetch.
#
# /chat calls web_search when the user turns web search on; /research gives the
# model both (as web_search and read_page, see agent.py).  web_fetch opens
# addresses that strangers can influence, so it goes through fetch_guard.py.

from __future__ import annotations

import asyncio
import codecs
import html
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from email.message import Message
from urllib.parse import urlsplit

import httpx

from config import settings
from fetch_guard import PublicOnlyTransport


class WebToolError(Exception):
    """A search or a page fetch failed.  The message is fit to show the LLM."""


def _reason(exc: Exception) -> str:
    # Some httpx errors, timeouts above all, have an empty message.
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


# ─── web_search ───────────────────────────────────────────────────────────────

_SEARCH_TIMEOUT_S = 15.0
_MAX_RESULTS = 10


@dataclass(frozen=True)
class _Engine:
    label: str
    needs: str        # the setting it can't work without
    needs_label: str
    search: Callable[[str, int], Awaitable[list[dict]]]


def search_engine() -> str:
    """The search engine the user picked (SEARCH_PROVIDER), once it is set up.

    There is no fallback to another engine: that would hide a broken setup,
    and could send queries to a company the user didn't choose."""
    name = settings.search_provider
    engine = _ENGINES.get(name)
    if engine is None:
        raise WebToolError(f"unknown search engine {name!r}: expected one of {sorted(_ENGINES)}")
    if not getattr(settings, engine.needs):
        raise WebToolError(f"{engine.label} has no {engine.needs_label}: add it in Settings > Web search")
    return name


def search_engine_label() -> str:
    """Display name of the engine in use."""
    return _ENGINES[search_engine()].label


async def web_search(query: str, limit: int = 5) -> list[dict]:
    """Search the web.  Returns [{"title", "url", "snippet"}, ...], best first.
    A result also has "date" (YYYY-MM-DD) when the engine knows the page's age."""
    engine = _ENGINES[search_engine()]
    limit = max(1, min(limit, _MAX_RESULTS))
    try:
        return (await engine.search(query, limit))[:limit]
    except (AttributeError, TypeError, ValueError) as exc:  # JSON, but not the shape we know
        raise WebToolError(f"{engine.label}: unexpected response: {_reason(exc)}") from exc


def dated_title(result: dict) -> str:
    """A result's title as the model sees it, so it can tell old from new."""
    title, date = result.get("title", ""), result.get("date")
    return f"{title} (dated {date})".strip() if date else title


async def _request(name: str, method: str, url: str, **kwargs) -> dict:
    """Ask a search engine for JSON.  No address guard: the URL is ours, and
    SearXNG is normally on the private network."""
    try:
        async with httpx.AsyncClient(timeout=_SEARCH_TIMEOUT_S, follow_redirects=True) as client:
            resp = await client.request(method, url, **kwargs)
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise WebToolError(f"{name}: request failed: {_reason(exc)}") from exc
    if resp.status_code != 200:
        raise WebToolError(f"{name}: status {resp.status_code}: {resp.text[:200]}")
    try:
        data = resp.json()
    except ValueError as exc:
        raise WebToolError(f"{name}: unexpected response: {_reason(exc)}") from exc
    if not isinstance(data, dict):
        raise WebToolError(f"{name}: unexpected response: not a JSON object")
    return data


_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _result(row: dict, snippet: str, date: str) -> dict:
    """One search result in our own shape.  snippet and date name the fields
    that this engine keeps them in."""
    text = row.get(snippet) or ""
    if isinstance(text, list):  # Exa returns several excerpts
        text = " … ".join(text)
    result = {"title": row.get("title") or "", "url": row.get("url") or "", "snippet": text}
    if day := _ISO_DATE.match(str(row.get(date) or "")):
        result["date"] = day[0]
    return result


async def _searxng(query: str, limit: int) -> list[dict]:
    # Needs "json" under search.formats: see docker/searxng/settings.yml.
    data = await _request(
        "SearXNG",
        "GET",
        f"{settings.searxng_base_url.rstrip('/')}/search",
        params={"q": query, "format": "json", "categories": "general"},
        headers={"Accept": "application/json"},
    )
    rows = data.get("results") or []
    # SearXNG asks other engines, and answers 200 even when they all block it.
    # Without this, a block would pass for "nothing was found".
    if not rows and (failed := data.get("unresponsive_engines")):
        reasons = ", ".join(f"{engine} ({why})" for engine, why in failed)
        raise WebToolError(f"SearXNG found nothing, and these engines didn't answer it: {reasons}")
    return [_result(r, snippet="content", date="publishedDate") for r in rows]


async def _exa(query: str, limit: int) -> list[dict]:
    data = await _request(
        "Exa",
        "POST",
        "https://api.exa.ai/search",
        json={"query": query, "numResults": limit, "contents": {"highlights": {"maxCharacters": 1000}}},
        headers={"x-api-key": settings.exa_api_key},
    )
    return [_result(r, snippet="highlights", date="publishedDate") for r in data.get("results") or []]


_STRONG = re.compile(r"</?strong>")


async def _brave(query: str, limit: int) -> list[dict]:
    data = await _request(
        "Brave",
        "GET",
        "https://api.search.brave.com/res/v1/web/search",
        params={"q": query, "count": limit, "search_lang": "en", "result_filter": "web"},
        headers={"Accept": "application/json", "X-Subscription-Token": settings.brave_search_api_key},
    )
    rows = (data.get("web") or {}).get("results") or []
    results = [_result(r, snippet="description", date="page_age") for r in rows]
    # Brave marks the words it matched with <strong>, and escapes the rest.
    return [r | {k: html.unescape(_STRONG.sub("", r[k])) for k in ("title", "snippet")} for r in results]


_ENGINES = {
    "searxng": _Engine("SearXNG", "searxng_base_url", "address", _searxng),
    "exa": _Engine("Exa", "exa_api_key", "API key", _exa),
    "brave": _Engine("Brave", "brave_search_api_key", "API key", _brave),
}


# ─── web_fetch ────────────────────────────────────────────────────────────────

# Raw HTML is mostly markup, so a long article can be several hundred KB
# before its text is extracted.
_MAX_FETCH_BYTES = 2 * 1024 * 1024

# For the whole fetch.  httpx's own timeouts restart with every chunk, so a
# server that drips one byte at a time would never hit them.
_FETCH_DEADLINE_S = 15.0

_FETCH_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; ResearchBot/1.0)",
    "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
}


async def web_fetch(url: str) -> dict:
    """Fetch a public URL and return its body as text.

    Markup is left in: web_pages.page_text turns HTML into readable text.
    Non-text responses such as PDFs and images come back with their content
    type and an empty body.

    Returns {"url", "final_url", "status", "content_type", "body", "truncated"};
    final_url differs from url after a redirect.
    """
    try:
        parts = urlsplit(url)
        valid = parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:  # e.g. an unclosed "[" in the host
        valid = False
    if not valid:
        raise WebToolError(f"invalid URL {url!r}: need a full http:// or https:// address")

    body = bytearray()
    try:
        async with (
            asyncio.timeout(_FETCH_DEADLINE_S),
            # A new client for every fetch, so no cookies carry over between pages.
            httpx.AsyncClient(
                transport=PublicOnlyTransport(),
                trust_env=False,  # see PublicOnlyTransport
                timeout=httpx.Timeout(_FETCH_DEADLINE_S, connect=5.0),
                follow_redirects=True,
                max_redirects=10,
                headers=_FETCH_HEADERS,
            ) as client,
            client.stream("GET", url) as resp,
        ):
            async for chunk in resp.aiter_bytes():
                body += chunk
                if len(body) > _MAX_FETCH_BYTES:
                    break
    except TimeoutError as exc:
        raise WebToolError(f"fetch failed: no full answer within {_FETCH_DEADLINE_S:.0f} s") from exc
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise WebToolError(f"fetch failed: {_reason(exc)}") from exc

    data = bytes(body[:_MAX_FETCH_BYTES])
    content_type, charset = _content_type(resp.headers.get("content-type", ""), data)
    return {
        "url": url,
        "final_url": str(resp.url),
        "status": resp.status_code,
        "content_type": content_type,
        "body": _decode(data, charset) if _is_text(content_type) else "",
        "truncated": len(body) > _MAX_FETCH_BYTES,
    }


def _content_type(header: str, body: bytes) -> tuple[str, str]:
    """(media type, charset) from the header, or a guess when there is none."""
    if header:
        msg = Message()
        msg["Content-Type"] = header
        return msg.get_content_type(), msg.get_content_charset() or ""
    start = body[:512].lower()
    if b"\0" in start or start.startswith(b"%pdf"):
        return "application/octet-stream", ""
    is_html = b"<html" in start or b"<!doctype html" in start
    return ("text/html" if is_html else "text/plain"), ""


def _is_text(content_type: str) -> bool:
    return (
        content_type.startswith("text/")
        or content_type.endswith(("+xml", "+json"))
        or content_type in ("application/xml", "application/json")
    )


# Matches <meta charset="x"> and <meta http-equiv=... content="...; charset=x">.
_META_CHARSET = re.compile(rb"""<meta[^>]+charset\s*=\s*["']?\s*([a-z0-9_:-]+)""", re.IGNORECASE)

# The page picks the charset, and Python has codecs no web page uses, some of
# them very slow on large input (punycode, idna).  So: only the web's own.
_WEB_CODECS = ("utf-8", "utf-16", "iso8859", "cp", "koi8", "mac", "gb", "big5",
               "euc_", "shift_jis", "iso2022_", "tis-620")


def _decode(body: bytes, charset: str) -> str:
    """Decode a page.  The charset comes from the HTTP header, else from a
    <meta> tag near the top, else UTF-8 is assumed."""
    if not charset and (m := _META_CHARSET.search(body[:4096])):
        charset = m[1].decode("ascii")
    try:
        codec = codecs.lookup(charset).name
    except (LookupError, ValueError):
        codec = "utf-8"
    if codec in ("iso8859-1", "ascii"):
        codec = "cp1252"  # what browsers do: pages say latin-1 and mean this
    if not codec.startswith(_WEB_CODECS):
        codec = "utf-8"
    return body.decode(codec, errors="replace")
