"""Unit tests for web_tools.web_fetch and the address guard in fetch_guard.py.

They run against real HTTP servers on 127.0.0.1, because a faked transport
would replace the very code under test.
"""

import asyncio
import gzip
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address

import pytest

import web_tools
from fetch_guard import PublicOnlyTransport, is_public
from web_tools import WebToolError, web_fetch


@pytest.fixture
def server():
    """server(headers, body, status) starts a server and returns it.
    .url is its address and .paths what was requested from it."""
    running = []

    def start(headers=None, body=b"", status=200, host="127.0.0.1"):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                srv.paths.append(self.path)
                self.send_response(status)
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.end_headers()
                try:
                    for part in [body] if isinstance(body, bytes) else body():
                        self.wfile.write(part)
                        self.wfile.flush()
                except OSError:
                    pass  # the client hung up, as the size and time tests expect

            def log_message(self, *args):
                pass

        srv = ThreadingHTTPServer((host, 0), Handler)
        srv.daemon_threads = True
        srv.block_on_close = False
        srv.paths = []
        srv.port = srv.server_address[1]
        srv.url = f"http://{host}:{srv.port}"
        threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
        running.append(srv)
        return srv

    yield start
    for srv in running:
        srv.shutdown()
        srv.server_close()


@pytest.fixture
def allow(monkeypatch):
    """allow("127.0.0.1") makes the guard treat only that address as public."""
    def configure(*addresses):
        accepted = {ip_address(a) for a in addresses}
        monkeypatch.setattr(web_tools, "PublicOnlyTransport",
                            lambda: PublicOnlyTransport(accepted.__contains__))
    return configure


# ─── The guard ────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("address, public", [
    ("8.8.8.8", True),
    ("172.32.0.1", True),  # just outside 172.16.0.0/12
    ("2606:4700:4700::1111", True),
    ("::ffff:8.8.8.8", True),
    ("127.0.0.1", False),
    ("0.0.0.0", False),
    ("10.0.0.5", False),
    ("172.18.0.2", False),  # Docker bridge
    ("192.168.1.1", False),
    ("169.254.169.254", False),  # cloud metadata
    ("100.100.1.1", False),
    ("192.0.0.9", False),
    ("224.0.0.1", False),
    ("255.255.255.255", False),
    ("::1", False),
    ("::", False),
    ("fe80::1", False),
    ("fe80::1%eth0", False),
    ("fd00::1", False),
    ("ff02::1", False),
    ("::ffff:127.0.0.1", False),
    ("::127.0.0.1", False),
    ("64:ff9b::7f00:1", False),
    ("64:ff9b::a9fe:a9fe", False),
    ("2002:7f00:1::", False),
    ("2001:0:4136:e378::7f00", False),
])
def test_is_public(address, public):
    assert is_public(ip_address(address)) is public


@pytest.mark.parametrize("host", [
    "127.0.0.1", "localhost", "[::ffff:127.0.0.1]", "0.0.0.0", "2130706433", "127.1",
])
async def test_local_services_are_refused(server, host):
    """Different spellings of the same machine, including a DNS name."""
    srv = server(body=b"secret")
    with pytest.raises(WebToolError, match="not a public internet address"):
        await web_fetch(f"http://{host}:{srv.port}")
    assert srv.paths == []


async def test_a_redirect_to_a_blocked_address_is_refused(server, allow):
    # 127.0.0.1 plays the public site, 127.0.0.2 the private one.
    allow("127.0.0.1")
    private = server(body=b"secret", host="127.0.0.2")
    public = server({"Location": private.url}, status=302)
    with pytest.raises(WebToolError, match=r"127\.0\.0\.2 is not a public"):
        await web_fetch(public.url)
    assert len(public.paths) == 1 and private.paths == []


async def test_a_name_is_looked_up_once_and_only_checked_addresses_are_used(server, allow, monkeypatch):
    """DNS rebinding: the first answer is public, the next one private."""
    allow("127.0.0.1")
    srv = server(body=b"public page")
    private = server(body=b"secret", host="127.0.0.2")
    answers = [["127.0.0.2", "127.0.0.1"], ["127.0.0.2"]]
    loop = asyncio.get_running_loop()
    real = loop.getaddrinfo

    async def fake(host, port, **kw):
        if host != "rebind.test":
            return await real(host, port, **kw)
        return [(2, 1, 6, "", (a, port)) for a in answers.pop(0)]

    monkeypatch.setattr(loop, "getaddrinfo", fake)
    page = await web_fetch(f"http://rebind.test:{srv.port}/")
    assert page["body"] == "public page"
    assert len(answers) == 1 and private.paths == []


async def test_proxy_settings_are_ignored(server, allow, monkeypatch):
    """Through a proxy, the guard would check the proxy's address."""
    allow("127.0.0.1")
    proxy, site = server(body=b"via proxy"), server(body=b"direct")
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, proxy.url)
    monkeypatch.setenv("NO_PROXY", "")
    monkeypatch.setenv("no_proxy", "")
    assert (await web_fetch(site.url))["body"] == "direct"
    assert proxy.paths == []


@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "gopher://example.com/", "/just/a/path", "example.com", "http://",
    "https://[broken", "",
])
async def test_only_full_web_addresses_are_accepted(url):
    with pytest.raises(WebToolError, match="invalid URL"):
        await web_fetch(url)


async def test_an_unknown_host_is_a_web_tool_error():
    with pytest.raises(WebToolError, match="cannot find"):
        await web_fetch("http://no-such-host.invalid/")


# ─── The page ─────────────────────────────────────────────────────────────────

async def test_returns_the_page_and_where_it_ended_up(server, allow):
    allow("127.0.0.1")
    target = server({"Content-Type": "text/html; charset=utf-8"}, "<p>Café</p>".encode())
    start = server({"Location": target.url + "/new"}, status=301)
    assert await web_fetch(start.url) == {
        "url": start.url, "final_url": target.url + "/new", "status": 200,
        "content_type": "text/html", "body": "<p>Café</p>", "truncated": False,
    }


async def test_an_error_status_is_returned_not_raised(server, allow):
    allow("127.0.0.1")
    assert (await web_fetch(server(status=404).url))["status"] == 404


@pytest.mark.parametrize("content_type, body, expected", [
    ("text/html; charset=ISO-8859-1", b"Caf\xe9 \x80", "Café €"),
    ("text/html", b'<meta charset="windows-1252">Caf\xe9', '<meta charset="windows-1252">Café'),
    ("text/plain; charset=Shift_JIS", "日本".encode("shift_jis"), "日本"),
    ("text/plain; charset=made-up", "Café".encode(), "Café"),
    ("text/plain; charset=punycode", b"abc-def", "abc-def"),
    ("text/plain", b"bad \xff byte", "bad \ufffd byte"),
])
async def test_charsets(server, allow, content_type, body, expected):
    allow("127.0.0.1")
    assert (await web_fetch(server({"Content-Type": content_type}, body).url))["body"] == expected


@pytest.mark.parametrize("headers, body, content_type, is_text", [
    ({"Content-Type": "application/pdf"}, b"%PDF-1.7 \xff", "application/pdf", False),
    ({"Content-Type": "application/ld+json"}, b"{}", "application/ld+json", True),
    ({}, b"<!DOCTYPE html><p>x", "text/html", True),
    ({}, b"plain words", "text/plain", True),
    ({}, b"%PDF-1.7", "application/octet-stream", False),
])
async def test_only_text_has_a_body(server, allow, headers, body, content_type, is_text):
    allow("127.0.0.1")
    page = await web_fetch(server(headers, body).url)
    assert page["content_type"] == content_type
    assert page["body"] == (body.decode() if is_text else "")


@pytest.mark.parametrize("body, truncated", [(b"0123456789", False), (b"0123456789A", True)])
async def test_long_pages_are_cut_off(server, allow, monkeypatch, body, truncated):
    allow("127.0.0.1")
    monkeypatch.setattr(web_tools, "_MAX_FETCH_BYTES", 10)
    page = await web_fetch(server({"Content-Type": "text/plain"}, body).url)
    assert (page["body"], page["truncated"]) == ("0123456789", truncated)


async def test_the_size_limit_counts_unpacked_bytes(server, allow):
    allow("127.0.0.1")
    srv = server({"Content-Type": "text/plain", "Content-Encoding": "gzip"},
                 gzip.compress(b"x" * 3_000_000))
    page = await web_fetch(srv.url)
    assert page["truncated"] and len(page["body"]) == 2 * 1024 * 1024


async def test_a_server_that_drips_forever_is_cut_off(server, allow, monkeypatch):
    allow("127.0.0.1")
    monkeypatch.setattr(web_tools, "_FETCH_DEADLINE_S", 0.3)
    stop = threading.Event()

    def drip():
        while not stop.wait(0.05):
            yield b"x"

    try:
        with pytest.raises(WebToolError, match="no full answer"):
            await web_fetch(server({"Content-Type": "text/plain"}, drip).url)
    finally:
        stop.set()
