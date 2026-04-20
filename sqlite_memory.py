from __future__ import annotations

import json
import re
import uuid
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import aiosqlite
from google.adk.memory.base_memory_service import BaseMemoryService, SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.genai import types
from typing_extensions import override

if TYPE_CHECKING:
    from google.adk.sessions.session import Session

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS memories (
    id           TEXT PRIMARY KEY,
    app_name     TEXT NOT NULL,
    user_id      TEXT NOT NULL,
    session_id   TEXT,
    author       TEXT,
    timestamp    TEXT,
    content_json TEXT NOT NULL,
    text         TEXT NOT NULL
)
"""

# Match ASCII words and CJK characters for multilingual keyword search.
_WORD_PATTERN = re.compile(r"[A-Za-z0-9\u4e00-\u9fff]+")


def _extract_words(text: str) -> set[str]:
    return {m.lower() for m in _WORD_PATTERN.findall(text)}


class SqliteMemoryService(BaseMemoryService):
    """Persistent memory service backed by a local SQLite database.

    Stores conversation events as serialized JSON and uses keyword matching
    for retrieval. Duplicate events are ignored via INSERT OR IGNORE on event id.
    """

    def __init__(self, db_path: str = "./memory.db") -> None:
        self._db_path = db_path

    async def _ensure_table(self, conn: aiosqlite.Connection) -> None:
        await conn.execute(_CREATE_TABLE)
        await conn.commit()

    @override
    async def add_session_to_memory(self, session: "Session") -> None:
        """Persist all text-bearing events from a session into SQLite."""
        async with aiosqlite.connect(self._db_path) as conn:
            await self._ensure_table(conn)
            for event in session.events:
                if not event.content or not event.content.parts:
                    continue
                text_parts = [p.text for p in event.content.parts if p.text]
                text = " ".join(text_parts).strip()
                if not text:
                    continue
                mem_id = event.id or str(uuid.uuid4())
                content_json = event.content.model_dump_json()
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO memories
                        (id, app_name, user_id, session_id, author, timestamp, content_json, text)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mem_id,
                        session.app_name,
                        session.user_id,
                        session.id,
                        event.author,
                        str(event.timestamp) if event.timestamp else None,
                        content_json,
                        text,
                    ),
                )
            await conn.commit()

    @override
    async def add_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        memories: Sequence[MemoryEntry],
        custom_metadata: Mapping[str, object] | None = None,
    ) -> None:
        """Adds explicit memory items directly to the SQLite memory service."""
        async with aiosqlite.connect(self._db_path) as conn:
            await self._ensure_table(conn)
            for entry in memories:
                if not entry.content or not entry.content.parts:
                    continue
                text_parts = [p.text for p in entry.content.parts if p.text]
                text = " ".join(text_parts).strip()
                if not text:
                    continue
                mem_id = entry.id or str(uuid.uuid4())
                content_json = entry.content.model_dump_json()
                await conn.execute(
                    """
                    INSERT OR IGNORE INTO memories
                        (id, app_name, user_id, session_id, author, timestamp, content_json, text)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        mem_id,
                        app_name,
                        user_id,
                        None,  # explicitly saved memory might not be tied to a session ID
                        entry.author,
                        str(entry.timestamp) if entry.timestamp else None,
                        content_json,
                        text,
                    ),
                )
            await conn.commit()

    @override
    async def search_memory(
        self, *, app_name: str, user_id: str, query: str
    ) -> SearchMemoryResponse:
        """Keyword-based search across all stored memories for this user."""
        query_words = _extract_words(query)
        if not query_words:
            return SearchMemoryResponse()

        async with aiosqlite.connect(self._db_path) as conn:
            await self._ensure_table(conn)
            async with conn.execute(
                "SELECT content_json, author, timestamp FROM memories "
                "WHERE app_name = ? AND user_id = ?",
                (app_name, user_id),
            ) as cursor:
                rows = await cursor.fetchall()

        memories: list[MemoryEntry] = []
        for content_json, author, timestamp in rows:
            try:
                content = types.Content.model_validate_json(content_json)
            except Exception:
                continue
            text = " ".join(p.text for p in content.parts if p.text)
            if not text:
                continue
            if query_words & _extract_words(text):
                memories.append(
                    MemoryEntry(
                        content=content,
                        author=author,
                        timestamp=timestamp,
                    )
                )

        return SearchMemoryResponse(memories=memories)
