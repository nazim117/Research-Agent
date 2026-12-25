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
from email.message import Message
from urllib.parse import parse_qs, urlsplit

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


def search_backend() -> str:
    """The search backend in use, best available first:

    1. searxng:    SEARXNG_BASE_URL is set (bundled in docker-compose.yml; no
                   API key, no cost per query)
    2. brave:      BRAVE_SEARCH_API_KEY is set
    3. duckduckgo: no setup, but scraped from HTML, so a last resort
    """
    if settings.searxng_base_url:
        return "searxng"
    if settings.brave_search_api_key:
        return "brave"
    return "duckduckgo"


async def web_search(query: str, limit: int = 5) -> list[dict]:
    """Search the web.  Returns [{"title", "url", "snippet"}, ...]."""
    search = {"searxng": _searxng, "brave": _brave, "duckduckgo": _duckduckgo}[search_backend()]
    limit = max(1, min(limit, _MAX_RESULTS))
    return (await search(query, limit))[:limit]


async def _get(name: str, url: str, params: dict, headers: dict) -> httpx.Response:
    """GET from a search backend.  No address guard: the URL is ours, and
    SearXNG is normally on the private network."""
    try:
        async with httpx.AsyncClient(timeout=_SEARCH_TIMEOUT_S, follow_redirects=True) as client:
            resp = await client.get(url, params=params, headers=headers)
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise WebToolError(f"{name}: request failed: {_reason(exc)}") from exc
    if resp.status_code != 200:
        raise WebToolError(f"{name}: status {resp.status_code}: {resp.text[:200]}")
    return resp


def _results(name: str, resp: httpx.Response, path: tuple[str, ...], snippet: str) -> list[dict]:
    """The result list at `path` in a JSON response, in our own shape."""
    try:
        rows = resp.json()
        for key in path:
            rows = rows.get(key) or {}
        return [
            {"title": r.get("title") or "", "url": r.get("url") or "", "snippet": r.get(snippet) or ""}
            for r in rows
        ]
    except (ValueError, AttributeError) as exc:
        raise WebToolError(f"{name}: unexpected response: {_reason(exc)}") from exc


async def _searxng(query: str, limit: int) -> list[dict]:
    # Needs "json" under search.formats: see docker/searxng/settings.yml.
    resp = await _get(
        "searxng",
        f"{settings.searxng_base_url.rstrip('/')}/search",
        {"q": query, "format": "json", "categories": "general"},
        {"Accept": "application/json"},
    )
    return _results("searxng", resp, ("results",), snippet="content")


async def _brave(query: str, limit: int) -> list[dict]:
    resp = await _get(
        "brave",
        "https://api.search.brave.com/res/v1/web/search",
        {"q": query, "count": limit, "search_lang": "en", "result_filter": "web"},
        {"Accept": "application/json", "X-Subscription-Token": settings.brave_search_api_key},
    )
    return _results("brave", resp, ("web", "results"), snippet="description")


# DuckDuckGo Lite writes class attributes in single quotes, after the href:
#   href="//duckduckgo.com/l/?uddg=...&amp;rut=..." class='result-link'>Title</a>
_DDG_LINK = re.compile(
    r"""href="(//duckduckgo\.com/l/\?uddg=[^"]+)"[^>]*class='result-link'>([^<]+)</a>"""
)
_DDG_SNIPPET = re.compile(r"class='result-snippet'[^>]*>([\s\S]*?)</td>")
_TAG = re.compile(r"<[^>]*>")


def _clean(fragment: str) -> str:
    """Text of an HTML fragment, with whitespace collapsed."""
    return " ".join(html.unescape(_TAG.sub(" ", fragment)).split())


async def _duckduckgo(query: str, limit: int) -> list[dict]:
    # A rate-limited request gets a 202 with a CAPTCHA, which _get reports as
    # a failure, so it doesn't pass for "nothing was found".
    resp = await _get(
        "duckduckgo",
        "https://lite.duckduckgo.com/lite/",
        {"q": query},
        {
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:120.0) Gecko/20100101 Firefox/120.0",
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )
    snippets = _DDG_SNIPPET.findall(resp.text)
    results = []
    for i, (href, title) in enumerate(_DDG_LINK.findall(resp.text)):
        # The link is a redirect that carries the real address in ?uddg=.
        target = parse_qs(urlsplit(html.unescape(href)).query).get("uddg", [""])[0]
        if target and _clean(title):
            snippet = _clean(snippets[i]) if i < len(snippets) else ""
            results.append({"title": _clean(title), "url": target, "snippet": snippet})
    return results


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
