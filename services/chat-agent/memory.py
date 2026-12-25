# SQLite-backed conversation store.
#
# Why SQLite?
#   An in-memory dict would work while the server is running, but the moment
#   the process restarts all history is gone.  SQLite writes to a file on disk,
#   so history survives restarts and (in Docker) can be stored on a mounted volume.
#
# Why aiosqlite?
#   FastAPI runs on an async event loop (asyncio).  The standard sqlite3 module
#   makes blocking system calls — while waiting for a disk write, it would freeze
#   the entire event loop and block every other request.  aiosqlite wraps sqlite3
#   in a background thread and gives us `await`-able versions of every call.

# Why the composite (project_id, session_id) index?
#   Every read scopes by BOTH project_id and session_id — never by one alone.
#   A single-column index on session_id would force SQLite to scan every row
#   where the session string matches, then filter by project_id in memory.
#   A composite index lets SQLite jump straight to the exact (project,session)
#   block on disk.  Matters more as the table grows.

import json

import aiosqlite


class ConversationStore:
    """Stores and retrieves chat messages for (project_id, session_id) pairs."""

    def __init__(self, db_path: str) -> None:
        # db_path comes from settings.sqlite_path so tests can pass a temp path.
        self.db_path = db_path

    async def init(self) -> None:
        """Create the messages table if it does not already exist.

        Called once at server startup (see main.py lifespan).  Using
        IF NOT EXISTS means it is safe to call on every restart.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT    NOT NULL,
                    session_id TEXT    NOT NULL,
                    role       TEXT    NOT NULL,
                    content    TEXT    NOT NULL,
                    created_at TEXT    DEFAULT (datetime('now')),
                    citations  TEXT
                )
                """
            )
            # Databases created before citations were saved lack the column.
            # Adding a nullable column is compatible, so it is done in place:
            # bumping SCHEMA_VERSION instead would wipe every conversation.
            cursor = await db.execute("PRAGMA table_info(messages)")
            columns = {row[1] for row in await cursor.fetchall()}
            if "citations" not in columns:
                await db.execute("ALTER TABLE messages ADD COLUMN citations TEXT")
            # Composite index — every read filters on (project_id, session_id)
            # so the index order matches the WHERE clause exactly.
            await db.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_project_session
                ON messages (project_id, session_id)
                """
            )
            await db.commit()

    async def reset(self) -> None:
        """Drop and recreate the messages table.

        Called by startup code when schema_version mismatches.  Per the
        deliberately loud — it runs exactly once per schema bump.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("DROP TABLE IF EXISTS messages")
            await db.commit()
        await self.init()

    async def append(
        self,
        project_id: str,
        session_id: str,
        role: str,
        content: str,
        citations: list[dict] | None = None,
    ) -> None:
        """Insert one message into the store.

        Args:
            project_id: Which project this message belongs to.  Required:
                        two messages with the same session_id but different
                        project_ids are treated as completely separate.
            session_id: Arbitrary string that groups messages into a conversation.
            role:       'user' or 'assistant'.
            content:    The message text.
            citations:  What an assistant reply could cite, stored as JSON next
                        to it.  A copy of the passages, not a pointer to them,
                        so an old answer still shows what the model read after
                        the document is re-ingested or deleted.
        """
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO messages (project_id, session_id, role, content, citations)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    project_id, session_id, role, content,
                    json.dumps(citations) if citations else None,
                ),
            )
            await db.commit()

    async def history(
        self,
        project_id: str,
        session_id: str,
        limit: int = 20,
    ) -> list[dict]:
        """Return the last `limit` messages for (project_id, session_id), oldest first.

        Returns a list of {"role": ..., "content": ...} dicts — exactly the
        format the DeepSeek (OpenAI-compatible) chat completions API expects.

        Why oldest-first?  The LLM reads the conversation in chronological order,
        just as a human would.  Reversing the list would confuse it.

        Why a limit?  Sending thousands of old messages would overflow the model's
        context window and cost more tokens.  20 messages covers most conversations.
        """
        rows = await self.history_with_citations(project_id, session_id, limit)
        # Drop citations: these dicts go to the LLM API as they are.
        return [{"role": r["role"], "content": r["content"]} for r in rows]

    async def history_with_citations(
        self,
        project_id: str,
        session_id: str,
        limit: int = 20,
    ) -> list[dict]:
        """Like history(), plus each message's saved "citations" ([] if none).
        For showing a conversation to the user, not for prompting."""
        async with aiosqlite.connect(self.db_path) as db:
            # Fetch the last N rows by id descending, then reverse to get
            # chronological order.  Filter by BOTH project_id and session_id —
            # the composite index handles this efficiently.
            cursor = await db.execute(
                """
                SELECT role, content, citations
                FROM (
                    SELECT role, content, citations, id
                    FROM messages
                    WHERE project_id = ? AND session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                )
                ORDER BY id ASC
                """,
                (project_id, session_id, limit),
            )
            rows = await cursor.fetchall()

        return [
            {
                "role": row[0],
                "content": row[1],
                "citations": json.loads(row[2]) if row[2] else [],
            }
            for row in rows
        ]
