from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3

import httpx
import pytest
from fastapi.testclient import TestClient

from app import task_writes
from app.main import create_app
from app.task_writes import CREATE_TASK, UPDATE_DEADLINE


@pytest.fixture
def task_db(tmp_path, monkeypatch):
    database = tmp_path / "taskmate.db"
    monkeypatch.setenv("TOOL_ASSISTANT_TASKMATE_DB", str(database))
    monkeypatch.setenv("TOOL_ASSISTANT_APPROVAL_KEY", "test-key-for-local-approvals-12345678")
    schema = Path(__file__).resolve().parents[2] / "TaskMate" / "database" / "schema.sql"
    if not schema.is_file():
        # Minimal subset of TaskMate's schema for a standalone project checkout.
        schema_text = """
            CREATE TABLE tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
                due_date TEXT, status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL DEFAULT (datetime('now')), updated_at TEXT,
                overdue_notified INTEGER NOT NULL DEFAULT 0
            );
        """
    else:
        schema_text = schema.read_text()
    with sqlite3.connect(database) as db:
        db.executescript(schema_text)
    return database


def model_for(tool, arguments):
    def respond(request):
        body = json.loads(request.content)
        if body["messages"][-1]["role"] == "tool":
            assert "confirmation_token" not in body["messages"][-1]["content"]
            return httpx.Response(200, json={"message": {"content": "Баталгаажуулах санал."}})
        return httpx.Response(200, json={"message": {"tool_calls": [
            {"function": {"name": tool, "arguments": arguments}}
        ]}})
    return httpx.MockTransport(respond)


def preview(client, tool):
    response = client.post("/chat", json={"message": "Даалгаврын санал гарга", "allowed_tools": [tool]})
    assert response.status_code == 200
    result = response.json()["results"][0]
    assert result["status"] == "pending_confirmation"
    return result["output"]


def test_proposal_does_not_write_and_concurrent_confirm_is_once(task_db):
    make_app = lambda: create_app(transport=model_for(CREATE_TASK, {"title": "Тайлан", "due_date": "2027-01-05"}))
    before = task_db.read_bytes()
    with TestClient(make_app()) as client:
        denied = client.post("/chat", json={"message": "Тайлан үүсгэ"}).json()
        assert denied["results"][0]["status"] == "permission_denied"
        proposal = preview(client, CREATE_TASK)
    assert task_db.read_bytes() == before
    assert proposal["change"]["title"] == "Тайлан"
    assert proposal["task_before"] is None

    # A new process with the same key can confirm or replay the proposal.
    with TestClient(make_app()) as client:
        token = proposal["confirmation_token"]
        assert client.post("/task-proposals/confirm", json={"confirmation_token": token + "x"}).status_code == 400
        assert client.post(
            "/task-proposals/confirm", json={"confirmation_token": token}, headers={"Origin": "https://elsewhere.test"}
        ).status_code == 403
        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(
                lambda _: client.post("/task-proposals/confirm", json={"confirmation_token": token}),
                range(2),
            ))
        assert all(response.status_code == 200 for response in responses)
        assert responses[0].json() == responses[1].json()
    with sqlite3.connect(task_db) as db:
        assert db.execute("SELECT title, due_date FROM tasks").fetchall() == [("Тайлан", "2027-01-05")]
        assert db.execute("SELECT count(*) FROM jarvis_task_approvals").fetchone() == (1,)


def test_deadline_preview_conflict_and_success(task_db):
    with sqlite3.connect(task_db) as db:
        db.execute("INSERT INTO tasks(id,title,due_date,overdue_notified) VALUES (8,'Тайлан','2027-01-01',1)")
    with TestClient(create_app(transport=model_for(UPDATE_DEADLINE, {"task_id": 8, "due_date": "2027-01-06"}))) as client:
        first = preview(client, UPDATE_DEADLINE)
        assert first["task_before"]["id"] == 8
        assert first["task_before"]["due_date"] == "2027-01-01"
        assert first["change"]["due_date"] == "2027-01-06"
        with sqlite3.connect(task_db) as db:
            db.execute("UPDATE tasks SET due_date = '2027-01-04' WHERE id = 8")
        assert client.post("/task-proposals/confirm", json={"confirmation_token": first["confirmation_token"]}).status_code == 409
        fresh = preview(client, UPDATE_DEADLINE)
        assert fresh["task_before"]["due_date"] == "2027-01-04"
        body = {"confirmation_token": fresh["confirmation_token"]}
        result = client.post("/task-proposals/confirm", json=body)
        assert result.json()["task"]["due_date"] == "2027-01-06"
        assert client.post("/task-proposals/confirm", json=body).json() == result.json()
    with sqlite3.connect(task_db) as db:
        assert db.execute("SELECT id, due_date, overdue_notified FROM tasks").fetchall() == [(8, "2027-01-06", 0)]


def test_expired_and_disabled_proposals_do_not_write(task_db, monkeypatch):
    now = [1_800_000_000]
    monkeypatch.setattr(task_writes, "time", lambda: now[0])
    with TestClient(create_app(transport=model_for(CREATE_TASK, {"title": "Түр санал"}))) as client:
        body = {"confirmation_token": preview(client, CREATE_TASK)["confirmation_token"]}
        now[0] += task_writes.TTL_SECONDS
        assert client.post("/task-proposals/confirm", json=body).status_code == 410
    monkeypatch.setenv("TOOL_ASSISTANT_ENABLED_TOOLS", "calculate")
    with TestClient(create_app()) as client:
        assert client.post("/task-proposals/confirm", json=body).status_code == 403
    with sqlite3.connect(task_db) as db:
        assert db.execute("SELECT count(*) FROM tasks").fetchone() == (0,)


def test_receipt_failure_rolls_back_task(task_db):
    with sqlite3.connect(task_db) as db:
        db.execute("CREATE TABLE jarvis_task_approvals (proposal_id TEXT PRIMARY KEY, result TEXT CHECK (0))")
    with TestClient(create_app(transport=model_for(CREATE_TASK, {"title": "Хадгалагдахгүй"}))) as client:
        body = {"confirmation_token": preview(client, CREATE_TASK)["confirmation_token"]}
        assert client.post("/task-proposals/confirm", json=body).status_code == 503
    with sqlite3.connect(task_db) as db:
        assert db.execute("SELECT count(*) FROM tasks").fetchone() == (0,)
