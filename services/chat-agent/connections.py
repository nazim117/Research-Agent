# connections.py: the user's accounts at outside services, reached over MCP.
#
# MCP (Model Context Protocol) is how services offer tools to AI apps.  The
# service runs an MCP server; this app is a client.  Signing in goes through
# OAuth: the user approves in their browser, the service sends the browser back
# to our callback route with a code, and we exchange that code for tokens.  The
# official SDK does discovery, registration, PKCE and token refresh.
#
# Rules that live here, in code, whatever a model says:
#   - Connection.call runs only the tools in `tools`, a fixed list of ones that
#     read.  The token itself may also allow writing, so this list is the lock.
#   - A project uses a connection only after the user turned it on for that
#     project (ProjectConnections), so an account never leaks into every project.

from __future__ import annotations

import json
import logging
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import aiosqlite
import httpx2
from mcp import Client, MCPError
from mcp.client.oauth import (
    AuthorizationRequiredError,
    FileOAuthStore,
    OAuthApp,
    OAuthError,
    OAuthStore,
)

logger = logging.getLogger("uvicorn.error")

# This app has one user, so all tokens are stored under one ID.
_USER = "local"
_CALL_TIMEOUT_S = 30.0


class ConnectionFailed(Exception):
    """The service could not be used.  The message is fit to show."""


class NotConnected(ConnectionFailed):
    """The user has to connect (again)."""


class SignInDeclined(ConnectionFailed):
    """The user, or the service, said no."""


@dataclass
class ConnectionStatus:
    state: str                      # not_connected | connected | expired
    workspace: str | None = None    # which account or workspace, if the service said


class Connection:
    """One MCP server that the user can sign in to."""

    def __init__(
        self,
        name: str,
        server_url: str,
        tools: Collection[str],
        store: OAuthStore,
        redirect_uri: str,
        label: str | None = None,
    ) -> None:
        self.name = name
        self.label = label or name.title()
        self.server_url = server_url
        self.tools = frozenset(tools)
        self._app = OAuthApp("Research Agent", store=store, redirect_uri=redirect_uri)
        self._auth = self._app.auth(server_url, user_id=_USER)

    async def status(self) -> ConnectionStatus:
        """From the stored tokens, without asking the service."""
        state = (await self._auth.status()).state
        if state == "not_authorized":
            return ConnectionStatus("not_connected")
        tokens = await self._auth.get_tokens()
        workspace = tokens.extra.get("workspace_name") if tokens else None
        return ConnectionStatus(
            "expired" if state == "expired" else "connected",
            workspace if isinstance(workspace, str) else None,
        )

    async def start(self, session_id: str) -> str:
        """The URL where the user approves the connection.  Only the browser
        with this session_id can finish it."""
        try:
            return (await self._auth.start_authorization(session_id=session_id)).url
        except (OAuthError, httpx2.HTTPError) as exc:
            logger.warning("%s: could not start signing in: %s", self.name, exc)
            raise ConnectionFailed(f"{self.label} could not be reached to sign in.  Try again later.") from exc

    async def finish(self, callback_url: str, session_id: str) -> None:
        """Handle the browser's return from the service."""
        try:
            await self._app.finish_authorization(callback_url, user_id=_USER, session_id=session_id)
        except OAuthError as exc:
            logger.warning("%s: signing in failed (%s): %s", self.name, exc.reason, exc)
            if exc.reason == "access_denied":
                raise SignInDeclined("access was not given") from exc
            raise ConnectionFailed("signing in did not work") from exc

    async def disconnect(self) -> None:
        """Forget the tokens, and tell the service to end them if it can."""
        await self._auth.delete_tokens()

    async def call(self, tool: str, args: dict) -> dict:
        """Run one tool on the server and return its JSON result.

        Opens a connection per call: researchers call from several tasks at
        once, and an open MCP session belongs to the task that opened it.
        """
        if tool not in self.tools:
            raise ValueError(f"{tool!r} is not an allowed tool of {self.name}")
        if (await self.status()).state != "connected":
            raise NotConnected(f"{self.label} is not connected.  The user can connect it in Settings > {self.label}")
        try:
            async with Client(
                self.server_url, auth=self._auth, read_timeout_seconds=_CALL_TIMEOUT_S,
                validate_tool_results=False,   # that costs a request for the list of tools
            ) as client:
                result = await client.call_tool(tool, args)
        except Exception as exc:
            raise self._failure(exc) from exc
        text = "\n".join(c.text for c in result.content if c.type == "text")
        if result.is_error:
            raise ConnectionFailed(f"{self.label} answered with an error: {text[:300]}")
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        if isinstance(data, dict):
            return data
        # MCP also has a field for JSON, and allows results in plain text.
        return result.structured_content if isinstance(result.structured_content, dict) else {"text": text}

    def _failure(self, exc: BaseException) -> Exception:
        """What to raise for an error from the SDK, which wraps some in groups."""
        while isinstance(exc, BaseExceptionGroup) and len(exc.exceptions) == 1:
            exc = exc.exceptions[0]
        if isinstance(exc, AuthorizationRequiredError):
            return NotConnected(
                f"{self.label} no longer accepts the connection.  The user can connect it again in "
                f"Settings > {self.label}"
            )
        logger.warning("%s: call failed: %r", self.name, exc)
        if isinstance(exc, MCPError):
            return ConnectionFailed(f"{self.label} answered with an error: {str(exc)[:300]}")
        return ConnectionFailed(f"{self.label} could not be reached")


def token_store(sqlite_path: str) -> FileOAuthStore:
    """Tokens live in a file of their own next to the database, readable by
    this user only.  They are never sent to the dashboard."""
    return FileOAuthStore(Path(sqlite_path).resolve().parent / "connections", encryption_key=None)


class ProjectConnections:
    """Which connections each project may use.  No row means no."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    async def init(self) -> None:
        """Create the table if it does not exist. Idempotent."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS project_connections (
                    project_id TEXT NOT NULL,
                    name       TEXT NOT NULL,
                    PRIMARY KEY (project_id, name)
                )
                """
            )
            await db.commit()

    async def enabled(self, project_id: str, name: str) -> bool:
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT 1 FROM project_connections WHERE project_id = ? AND name = ?", (project_id, name),
            )
            return await cursor.fetchone() is not None

    async def set_enabled(self, project_id: str, name: str, enabled: bool) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "INSERT OR IGNORE INTO project_connections (project_id, name) VALUES (?, ?)" if enabled
                else "DELETE FROM project_connections WHERE project_id = ? AND name = ?",
                (project_id, name),
            )
            await db.commit()

    async def delete_by_connection(self, name: str) -> None:
        """Turn it off everywhere (called on disconnect): the next account that
        is connected may be another one."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("DELETE FROM project_connections WHERE name = ?", (name,))
            await db.commit()

    async def delete_by_project(self, project_id: str) -> None:
        """Remove all rows of a project (called on project delete)."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("DELETE FROM project_connections WHERE project_id = ?", (project_id,))
            await db.commit()
