"""TaskMate proposals and explicitly confirmed SQLite writes."""

import asyncio
import base64
from contextlib import closing
from datetime import date, datetime, timezone
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
import sqlite3
from time import time
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from app.tools import Arguments, SourceError, Tool


CREATE_TASK = "propose_task_create"
UPDATE_DEADLINE = "propose_task_deadline"
TTL_SECONDS = 900
DateText = Annotated[str, Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")]


class DeadlineArguments(Arguments):
    due_date: DateText | None = None

    @field_validator("due_date")
    @classmethod
    def valid_date(cls, value):
        if value is not None:
            date.fromisoformat(value)
        return value


class CreateTask(DeadlineArguments):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200, pattern=r"^[^\x00]*$")]
    description: Annotated[str, StringConstraints(max_length=1000, pattern=r"^[^\x00]*$")] = ""


class ChangeDeadline(DeadlineArguments):
    task_id: Annotated[int, Field(ge=1, le=2**63 - 1)]
    due_date: DateText


class Confirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirmation_token: Annotated[str, StringConstraints(min_length=1, max_length=24000)]


def db_connection(path: Path, *, writable=False):
    mode = "rw" if writable else "ro"
    db = sqlite3.connect(f"{path.as_uri()}?mode={mode}", uri=True, timeout=3)
    db.row_factory = sqlite3.Row
    return db


def get_task(db, task_id):
    row = db.execute(
        "SELECT id, title, status, due_date, created_at, updated_at FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()
    return dict(row) if row else None


def task_stamp(task: dict) -> str:
    return sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()


class TaskApprovals:
    def __init__(self, path: Path, key: bytes):
        self.path = path
        self.key = key

    def signature(self, payload: str):
        message = f"jarvis-task-approval-v1\n{self.path}\n{payload}".encode()
        return hmac.digest(self.key, message, "sha256").hex()

    def proposal(self, operation: str, change: dict, before: dict | None = None):
        expiry = int(time()) + TTL_SECONDS
        proposal = {
            "proposal_id": str(uuid4()), "operation": operation,
            "expires_at": datetime.fromtimestamp(expiry, timezone.utc).isoformat(),
            "task_before": {**before, "title": before["title"][:240]} if before else None,
            "change": change,
        }
        signed = {**proposal, "task_stamp": task_stamp(before) if before else None}
        payload = base64.urlsafe_b64encode(
            json.dumps(signed, separators=(",", ":")).encode()
        ).decode().rstrip("=")
        return {**proposal, "confirmation_token": f"{payload}.{self.signature(payload)}"}

    def preview_deadline(self, args: ChangeDeadline):
        try:
            with closing(db_connection(self.path)) as db:
                task = get_task(db, args.task_id)
        except sqlite3.Error:
            raise SourceError("source_unavailable") from None
        if task is None:
            raise SourceError("source_not_found")
        return self.proposal("update_deadline", {"due_date": args.due_date}, task)

    def preview_create(self, args: CreateTask):
        # Verify TaskMate is initialized without creating a file or mutating its schema.
        try:
            with closing(db_connection(self.path)) as db:
                db.execute("SELECT id, title, description, due_date FROM tasks LIMIT 0")
        except sqlite3.Error:
            raise SourceError("source_unavailable") from None
        return self.proposal("create", args.model_dump())

    def confirm(self, token: str, enabled: frozenset[str]):
        payload, separator, signature = token.partition(".")
        if not separator or not hmac.compare_digest(signature.encode(), self.signature(payload).encode()):
            raise HTTPException(400, "Invalid confirmation token")
        proposal = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        required = CREATE_TASK if proposal["operation"] == "create" else UPDATE_DEADLINE
        if required not in enabled:
            raise HTTPException(403, "This action is disabled by the server allowlist")
        proposal_id = proposal["proposal_id"]
        try:
            with closing(db_connection(self.path, writable=True)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("""
                    CREATE TABLE IF NOT EXISTS jarvis_task_approvals (
                        proposal_id TEXT PRIMARY KEY,
                        result TEXT NOT NULL
                    )
                """)
                receipt = db.execute(
                    "SELECT result FROM jarvis_task_approvals WHERE proposal_id = ?", (proposal_id,)
                ).fetchone()
                if receipt is not None:
                    return json.loads(receipt["result"])
                if datetime.fromisoformat(proposal["expires_at"]).timestamp() <= time():
                    raise HTTPException(410, "Proposal expired; request a fresh preview")
                task = self.apply(db, proposal)
                result = {"proposal_id": proposal_id, "status": "applied", "task": task}
                db.execute(
                    "INSERT INTO jarvis_task_approvals (proposal_id, result) VALUES (?, ?)",
                    (proposal_id, json.dumps(result, ensure_ascii=False)),
                )
                return result
        except sqlite3.Error:
            raise HTTPException(503, "TaskMate write unavailable; retry the same confirmation") from None

    def apply(self, db, proposal):
        change = proposal["change"]
        if proposal["operation"] == "create":
            cursor = db.execute(
                "INSERT INTO tasks (title, description, due_date) VALUES (?, ?, ?)",
                (change["title"], change["description"], change["due_date"]),
            )
            task_id = cursor.lastrowid
        else:
            before = proposal["task_before"]
            task_id = before["id"]
            current = get_task(db, task_id)
            if current is None or task_stamp(current) != proposal["task_stamp"]:
                raise HTTPException(409, "Task changed since preview; request a fresh proposal")
            columns = {row["name"] for row in db.execute("PRAGMA table_info(tasks)")}
            reset = ", overdue_notified = 0" if "overdue_notified" in columns else ""
            db.execute(
                f"UPDATE tasks SET due_date = ?, updated_at = datetime('now'){reset} WHERE id = ?",
                (change["due_date"], task_id),
            )
        return get_task(db, task_id)


def task_write_tools():
    database = os.environ.get("TOOL_ASSISTANT_TASKMATE_DB")
    key = os.environ.get("TOOL_ASSISTANT_APPROVAL_KEY")
    if not key:
        return {}, None
    if not database or len(key.encode()) < 32:
        raise ValueError("Task write approval needs a TaskMate path and an approval key of at least 32 bytes")
    service = TaskApprovals(Path(database).expanduser().resolve(), key.encode())

    async def create(args):
        return await asyncio.to_thread(service.preview_create, args)

    async def deadline(args):
        return await asyncio.to_thread(service.preview_deadline, args)

    tools = {
        CREATE_TASK: Tool("Preview a new TaskMate task. Does not create it. Requires human confirmation.",
                          CreateTask, create, requires_confirmation=True),
        UPDATE_DEADLINE: Tool("Preview changing a TaskMate task deadline by its exact ID. Requires human confirmation.",
                              ChangeDeadline, deadline, requires_confirmation=True),
    }
    return tools, service


def task_approval_router(service: TaskApprovals, enabled: frozenset[str]):
    router = APIRouter(prefix="/task-proposals", tags=["TaskMate approvals"])

    @router.post("/confirm")
    def confirm(request: Confirmation):
        return service.confirm(request.confirmation_token, enabled)

    return router
