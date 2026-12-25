import json
from datetime import datetime
import sqlite3
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient

from app.main import create_app
from app.sources import DOCUMENTS, MEMORY, TASKS, TASK_ZONE


def model_selects(*names):
    def respond(request):
        body = json.loads(request.content)
        if body["messages"][-1]["role"] == "tool":
            return httpx.Response(200, json={"message": {"content": "Эх сурвалжийн үр дүнг шалгалаа."}})
        offered = {tool["function"]["name"] for tool in body.get("tools", [])}
        assert set(names) <= offered
        return httpx.Response(200, json={"message": {"tool_calls": [
            {"function": {"name": name, "arguments": {} if name == TASKS else {"query": "тайлан"}}}
            for name in names
        ]}})
    return httpx.MockTransport(respond)


def test_sources_return_original_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("TOOL_ASSISTANT_DOCUMENTS_URL", "http://127.0.0.1:8001")
    monkeypatch.setenv("TOOL_ASSISTANT_MEMORY_URL", "http://127.0.0.1:8002")
    db_path = tmp_path / "taskmate.db"
    monkeypatch.setenv("TOOL_ASSISTANT_TASKMATE_DB", str(db_path))
    today = datetime.now(TASK_ZONE).date().isoformat()
    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE tasks (id INTEGER, title TEXT, status TEXT, due_date TEXT, scheduled_at TEXT)")
        db.executemany("INSERT INTO tasks VALUES (?, ?, ?, ?, ?)", [
            (11, "Тайлан", "pending", today, None),
            (12, "Дууссан ажил", "completed", today, None),
            (13, "Уулзалт", "pending", None, today + "T09:00:00"),
            (14, "Хуучин ажил", "pending", "2000-01-01", None),
        ])
    before = db_path.read_bytes()
    document_id, memory_id = str(uuid4()), str(uuid4())

    def sources(request):
        if request.url.port == 8001:
            assert request.method == "POST" and request.url.path == "/api/documents/search"
            return httpx.Response(200, json={"mode": "hybrid", "sources": [{
                "document_id": document_id, "filename": "тайлан.pdf", "page": 3, "section": 5, "text": "Тайлан",
            }]})
        assert request.method == "GET" and request.url.path == "/memories/search"
        return httpx.Response(200, json={"mode": "lexical", "fallback_reason": "Vector unavailable", "results": [{
            "id": memory_id, "kind": "goal", "title": "Тайлан", "content": "Баасан гарагт",
        }]})

    names = [DOCUMENTS, MEMORY, TASKS]
    with TestClient(create_app(transport=model_selects(*names), source_transport=httpx.MockTransport(sources))) as client:
        response = client.post("/chat", json={"message": "Тайлантай холбоотой баримт, зорилго, өнөөдрийн ажил", "allowed_tools": names})
    assert response.status_code == 200
    documents, memory, tasks = [result["output"] for result in response.json()["results"]]
    assert documents["items"][0]["source_id"] == document_id
    assert documents["items"][0]["file_url"].endswith("#page=3")
    assert memory["items"][0]["source_id"] == memory_id
    assert memory["notice"] == "Vector unavailable"
    assert {row["source_id"] for row in tasks["items"]} == {11, 13}
    assert db_path.read_bytes() == before


def test_partial_failure_and_no_implicit_read_permission(monkeypatch):
    monkeypatch.setenv("TOOL_ASSISTANT_DOCUMENTS_URL", "http://127.0.0.1:8001")
    monkeypatch.setenv("TOOL_ASSISTANT_MEMORY_URL", "http://127.0.0.1:8002")
    upstream_calls = []

    def sources(request):
        upstream_calls.append(request.url.port)
        if request.url.port == 8001:
            raise httpx.ReadTimeout("upstream timed out")
        return httpx.Response(200, json={"mode": "hybrid", "results": []})

    def model(request):
        body = json.loads(request.content)
        if body["messages"][-1]["role"] == "tool":
            return httpx.Response(200, json={"message": {"content": "Үр дүн."}})
        return httpx.Response(200, json={"message": {"tool_calls": [
            {"function": {"name": name, "arguments": {"query": "тайлан"}}}
            for name in (DOCUMENTS, MEMORY)
        ]}})

    with TestClient(create_app(transport=httpx.MockTransport(model), source_transport=httpx.MockTransport(sources))) as client:
        denied = client.post("/chat", json={"message": "тайлан"}).json()
        assert [entry["status"] for entry in denied["results"]] == ["permission_denied", "permission_denied"]
        assert not upstream_calls
        partial = client.post("/chat", json={"message": "тайлан", "allowed_tools": [DOCUMENTS, MEMORY]}).json()
        assert [entry["status"] for entry in partial["results"]] == ["source_timeout", "ok"]
        assert partial["results"][1]["output"]["items"] == []


def test_missing_task_database_does_not_create_file(tmp_path, monkeypatch):
    path = tmp_path / "missing.db"
    monkeypatch.setenv("TOOL_ASSISTANT_TASKMATE_DB", str(path))
    with TestClient(create_app(transport=model_selects(TASKS))) as client:
        response = client.post("/chat", json={"message": "Өнөөдрийн ажил", "allowed_tools": [TASKS]})
    assert response.json()["results"][0]["status"] == "source_unavailable"
    assert not path.exists()
