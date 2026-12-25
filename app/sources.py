"""Read-only adapters for existing JARVIS projects."""

import asyncio
from contextlib import closing
from datetime import datetime
import os
from pathlib import Path
import sqlite3
from time import monotonic
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import UUID
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, Field, StringConstraints

from app.tools import Arguments, SourceError, Tool


DOCUMENTS = "search_documents"
MEMORY = "search_memory"
TASKS = "list_today_tasks"
SOURCE_TIMEOUT = 3.0
TASK_ZONE = ZoneInfo("Asia/Ulaanbaatar")
SEARCH_LIMIT = 5


def local_origin(value: str, variable: str) -> str:
    url = urlsplit(value)
    if (
        url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"}
        or url.username is not None or url.password is not None
        or url.path not in {"", "/"} or url.fragment or url.query
    ):
        raise ValueError(f"{variable} must be a local HTTP origin")
    return value.rstrip("/")


class DocumentQuery(Arguments):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=400, pattern=r"^[^\x00]*$")]


class MemoryQuery(Arguments):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400, pattern=r"^[^\x00]*$")]
    kind: Literal["profile", "interest", "goal", "conversation"] | None = None


class TodayQuery(Arguments):
    pass


class DocumentHit(BaseModel):
    document_id: UUID
    filename: str
    page: int | None
    section: int
    text: str


class DocumentResponse(BaseModel):
    sources: list[DocumentHit]
    mode: str
    notice: str | None = None


class MemoryHit(BaseModel):
    id: UUID
    kind: Literal["profile", "interest", "goal", "conversation"]
    title: str
    content: str


class MemoryResponse(BaseModel):
    results: list[MemoryHit]
    mode: str
    fallback_reason: str | None = None


async def fetch(method, origin, path, response_type, *, transport=None, **kwargs):
    try:
        async with asyncio.timeout(SOURCE_TIMEOUT):
            async with httpx.AsyncClient(
                base_url=origin, timeout=SOURCE_TIMEOUT, trust_env=False, transport=transport
            ) as client:
                response = await client.request(method, path, **kwargs)
                response.raise_for_status()
                return response_type.model_validate(response.json())
    except (TimeoutError, httpx.TimeoutException):
        raise SourceError("source_timeout") from None
    except httpx.HTTPError:
        raise SourceError("source_unavailable") from None
    except ValueError:
        raise SourceError("source_invalid_response") from None


def task_rows(path: Path):
    today = datetime.now(TASK_ZONE).date().isoformat()
    deadline = monotonic() + SOURCE_TIMEOUT
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.5)) as database:
            database.set_progress_handler(lambda: monotonic() >= deadline, 1000)
            database.row_factory = sqlite3.Row
            columns = {row["name"] for row in database.execute("PRAGMA table_info(tasks)")}
            due = "due_date" if "due_date" in columns else "NULL"
            scheduled = "scheduled_at" if "scheduled_at" in columns else "NULL"
            rows = database.execute(
                f"""
                SELECT id AS source_id, substr(title, 1, 240) AS title,
                    {due} AS due_date, {scheduled} AS scheduled_at
                FROM tasks
                WHERE status = 'pending' AND ({due} = ? OR substr({scheduled}, 1, 10) = ?)
                ORDER BY {scheduled} IS NULL, {scheduled}, id
                LIMIT 21
                """,
                (today, today),
            ).fetchall()
    except sqlite3.Error as error:
        if getattr(error, "sqlite_errorcode", None) in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED, sqlite3.SQLITE_INTERRUPT}:
            raise SourceError("source_timeout") from None
        raise SourceError("source_unavailable") from None
    return {"date": today, "timezone": TASK_ZONE.key, "items": [dict(row) for row in rows[:20]], "truncated": len(rows) > 20}


def source_tools(transport=None) -> dict[str, Tool]:
    tools = {}
    documents = os.environ.get("TOOL_ASSISTANT_DOCUMENTS_URL")
    memory = os.environ.get("TOOL_ASSISTANT_MEMORY_URL")
    taskmate = os.environ.get("TOOL_ASSISTANT_TASKMATE_DB")

    if documents:
        document_origin = local_origin(documents, "TOOL_ASSISTANT_DOCUMENTS_URL")

        async def search_documents(args: DocumentQuery):
            result = await fetch(
                "POST", document_origin, "/api/documents/search", DocumentResponse, transport=transport,
                json={"question": args.query, "mode": "hybrid"},
            )
            items = []
            for hit in result.sources[:SEARCH_LIMIT]:
                file_url = f"{document_origin}/api/documents/{hit.document_id}/file"
                if hit.page is not None:
                    file_url += f"#page={hit.page}"
                items.append({
                    "source_id": str(hit.document_id), "filename": hit.filename, "section": hit.section,
                    "page": hit.page, "excerpt": hit.text[:800], "file_url": file_url,
                })
            return {"mode": result.mode, "notice": result.notice, "items": items}

        tools[DOCUMENTS] = Tool(
            "Search saved documents or files (баримт, файл) for cited excerpts. Query must describe the document topic.",
            DocumentQuery, search_documents,
        )

    if memory:
        memory_origin = local_origin(memory, "TOOL_ASSISTANT_MEMORY_URL")

        async def search_memory(args: MemoryQuery):
            params = {"q": args.query, "mode": "hybrid", "limit": SEARCH_LIMIT}
            if args.kind:
                params["kind"] = args.kind
            result = await fetch(
                "GET", memory_origin, "/memories/search", MemoryResponse, transport=transport, params=params
            )
            return {
                "mode": result.mode,
                "notice": result.fallback_reason,
                "items": [{
                    "source_id": str(hit.id), "kind": hit.kind, "title": hit.title,
                    "excerpt": hit.content[:600],
                } for hit in result.results[:SEARCH_LIMIT]],
            }

        tools[MEMORY] = Tool(
            "Search personal memories, preferences, goals or past decisions (санах ой, зорилго, өмнөх шийдвэр).",
            MemoryQuery, search_memory,
        )

    if taskmate:
        task_path = Path(taskmate).expanduser().resolve()

        async def list_today_tasks(_args: TodayQuery):
            try:
                async with asyncio.timeout(SOURCE_TIMEOUT):
                    return await asyncio.to_thread(task_rows, task_path)
            except TimeoutError:
                raise SourceError("source_timeout") from None

        tools[TASKS] = Tool(
            "List TaskMate pending tasks due or scheduled today (өнөөдрийн хийх ажил). Takes no arguments.",
            TodayQuery, list_today_tasks,
        )
    return tools
