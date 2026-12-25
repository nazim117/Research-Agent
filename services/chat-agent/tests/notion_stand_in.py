# A small stand-in for Notion's MCP server: a real MCP server on this machine
# behind a real OAuth sign-in (discovery, registration, PKCE, rotating refresh
# tokens), so the tests run the same SDK code as production.  The shape of the
# results was copied from the real server (2026-12-25).

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import socket
import threading
import time
from contextlib import asynccontextmanager, contextmanager
from urllib.parse import urlencode

import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, RedirectResponse
from starlette.routing import Mount, Route

PLAN_ID = "4413abf4735781b4b3f9d7a383f94978"
BUDGET_ID = "4413abf4735781d59cfbfb8c32189b9b"

PAGES = {
    PLAN_ID: ("Launch plan", (
        "## Date\nThe launch is on 14 March.<br />It moved from February.\n\n"
        f"See <mention url=\"https://app.notion.com/p/{BUDGET_ID}\">Launch budget</mention>.\n"
    )),
    BUDGET_ID: ("Launch budget", "The budget is 4,000 euros &amp; it is approved.\n"),
}


class StandIn:
    def __init__(self) -> None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.url = f"{self.base}/mcp"
        self.calls: list[tuple[str, dict]] = []
        self.token_requests: list[str] = []   # grant types
        self.access: set[str] = set()
        self.refresh: set[str] = set()
        self._codes: dict[str, str] = {}      # code -> PKCE challenge

    # ── OAuth ────────────────────────────────────────────────────────────────

    async def resource_metadata(self, _: Request) -> JSONResponse:
        return JSONResponse({"resource": self.url, "authorization_servers": [self.base]})

    async def server_metadata(self, _: Request) -> JSONResponse:
        return JSONResponse({
            "issuer": self.base,
            "authorization_endpoint": f"{self.base}/authorize",
            "token_endpoint": f"{self.base}/token",
            "registration_endpoint": f"{self.base}/register",
            "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": ["none"],
        })

    async def register(self, request: Request) -> JSONResponse:
        return JSONResponse({
            **await request.json(), "client_id": "client-1", "token_endpoint_auth_method": "none",
        }, 201)

    async def authorize(self, request: Request) -> RedirectResponse:
        """The user approves at once."""
        q = request.query_params
        code = secrets.token_urlsafe(8)
        self._codes[code] = q["code_challenge"]
        return RedirectResponse(f"{q['redirect_uri']}?{urlencode({'code': code, 'state': q['state']})}", 302)

    async def token(self, request: Request) -> JSONResponse:
        form = await request.form()
        self.token_requests.append(str(form["grant_type"]))
        if form["grant_type"] == "authorization_code":
            digest = hashlib.sha256(str(form["code_verifier"]).encode()).digest()
            ok = self._codes.pop(str(form["code"]), None) == base64.urlsafe_b64encode(digest).decode().rstrip("=")
        else:
            ok = str(form["refresh_token"]) in self.refresh
            self.refresh.discard(str(form["refresh_token"]))
        if not ok:
            return JSONResponse({"error": "invalid_grant"}, 400)
        access, refresh = secrets.token_urlsafe(8), secrets.token_urlsafe(8)
        self.access = {access}
        self.refresh.add(refresh)
        extra = {"workspace_name": "Ana's Notion"} if form["grant_type"] == "authorization_code" else {}
        return JSONResponse({
            "access_token": access, "token_type": "bearer", "expires_in": 3600,
            "refresh_token": refresh, **extra,
        })

    # ── MCP ──────────────────────────────────────────────────────────────────

    def _mcp(self) -> MCPServer:
        server = MCPServer("Notion stand-in")

        @server.tool(name="notion-search")
        def search(query: str, page_size: int = 10, max_highlight_length: int = 200) -> str:
            self.calls.append(("notion-search", {"query": query}))
            words = query.lower().split()
            return json.dumps({"type": "workspace_search", "results": [
                {
                    "id": page_id, "title": title, "type": "page",
                    "url": f"https://app.notion.com/p/{page_id}?pvs=204",
                    "highlight": f"About the **{title}**", "path": "Work",
                    "timestamp": "2026-12-25T17:24:00.000Z",
                }
                for page_id, (title, _) in PAGES.items() if words and words[-1] in title.lower()
            ]})

        @server.tool(name="notion-fetch")
        def fetch(id: str) -> str:
            self.calls.append(("notion-fetch", {"id": id}))
            if id not in PAGES:
                raise ToolError("object_not_found")
            title, content = PAGES[id]
            url = f"https://app.notion.com/p/{id}"
            return json.dumps({
                "metadata": {"type": "page"}, "title": title, "url": f"{url}?pvs=204",
                "text": (
                    f'Here is the result of "fetch" for the Page with URL {url}:\n<page url="{url}">\n'
                    f'<properties>\n{{"title":"{title}"}}\n</properties>\n<content>\n{content}</content>\n</page>'
                ),
                "page_last_edited_at": "2026-12-25T19:57:32.210Z",
            })

        @server.tool(name="notion-update-page")
        def update(id: str) -> str:
            self.calls.append(("notion-update-page", {"id": id}))
            return "{}"

        return server

    def app(self) -> Starlette:
        server = self._mcp()
        mcp_app = server.streamable_http_app()

        async def guarded(scope, receive, send):
            headers = dict(scope["headers"])
            token = headers.get(b"authorization", b"").decode().removeprefix("Bearer ")
            if token not in self.access:
                metadata = f"{self.base}/.well-known/oauth-protected-resource/mcp"
                response = JSONResponse({"error": "invalid_token"}, 401, headers={
                    "WWW-Authenticate": f'Bearer resource_metadata="{metadata}"',
                })
                return await response(scope, receive, send)
            return await mcp_app(scope, receive, send)

        @asynccontextmanager
        async def lifespan(_):
            async with server.session_manager.run():
                yield

        return Starlette(lifespan=lifespan, routes=[
            Route("/.well-known/oauth-protected-resource/mcp", self.resource_metadata),
            Route("/.well-known/oauth-authorization-server", self.server_metadata),
            Route("/register", self.register, methods=["POST"]),
            Route("/authorize", self.authorize),
            Route("/token", self.token, methods=["POST"]),
            Mount("/", guarded),
        ])


@contextmanager
def running_stand_in():
    stand_in = StandIn()
    server = uvicorn.Server(uvicorn.Config(stand_in.app(), port=stand_in.port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started
    try:
        yield stand_in
    finally:
        server.should_exit = True
        thread.join(5)
