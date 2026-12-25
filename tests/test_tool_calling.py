import json

import httpx
from fastapi.testclient import TestClient

from app.main import create_app


def call(name, arguments):
    return {"function": {"name": name, "arguments": arguments}}


def test_tool_selection_result_and_final_answer():
    requests = []

    def ollama(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(200, json={"message": {"tool_calls": [
                call("calculate", {"operation": "multiply", "left": 42, "right": 17}),
            ]}})
        return httpx.Response(200, json={"message": {"content": "Хариу нь 714."}})

    with TestClient(create_app(transport=httpx.MockTransport(ollama))) as client:
        result = client.post("/chat", json={"message": "42-ыг 17-оор үржүүл", "allowed_tools": ["calculate"]})
    assert result.status_code == 200
    assert result.json()["results"] == [{"tool": "calculate", "status": "ok", "output": {"value": 714}}]
    assert result.json()["reply"] == "Хариу нь 714."
    assert [entry["function"]["name"] for entry in requests[0]["tools"]] == ["calculate"]
    assert requests[0]["tools"][0]["function"]["parameters"]["additionalProperties"] is False
    assert "tools" not in requests[1]
    assert requests[1]["messages"][-1]["tool_name"] == "calculate"
    assert json.loads(requests[1]["messages"][-1]["content"])["output"] == {"value": 714}


def test_server_and_request_permissions_and_arguments(monkeypatch):
    monkeypatch.setenv("TOOL_ASSISTANT_ENABLED_TOOLS", "calculate,shift_date")

    def ollama(request):
        if "tools" not in json.loads(request.content):
            return httpx.Response(200, json={"message": {"content": "Хэрэгслийн алдаа."}})
        return httpx.Response(200, json={"message": {"tool_calls": [
            call("shift_date", {"start_date": "2026-12-25", "days": 1}),
            call("unknown", {}),
            call("calculate", {"operation": "add", "left": "2", "right": 5}),
            call("calculate", {"operation": "divide", "left": 1, "right": 0}),
        ]}})

    with TestClient(create_app(transport=httpx.MockTransport(ollama))) as client:
        assert len(client.get("/tools").json()) == 2
        assert client.post("/chat", json={"message": "x", "allowed_tools": ["get_local_time"]}).status_code == 403
        result = client.post("/chat", json={"message": "x", "allowed_tools": ["calculate"]})
    assert [entry["status"] for entry in result.json()["results"]] == [
        "permission_denied", "unknown_tool", "invalid_arguments", "execution_error"
    ]


def test_failed_final_reply_preserves_result():
    def ollama(request):
        if "tools" not in json.loads(request.content):
            return httpx.Response(503)
        return httpx.Response(200, json={"message": {"tool_calls": [
            call("shift_date", {"start_date": "2028-02-28", "days": 1}),
        ]}})

    with TestClient(create_app(transport=httpx.MockTransport(ollama))) as client:
        result = client.post("/chat", json={"message": "Маргаашийн огноо"})
    assert result.json()["reply"] is None
    assert result.json()["reply_error"]
    assert result.json()["results"][0]["output"] == {"date": "2028-02-29"}


def test_excessive_batch_and_wrong_origin_are_rejected():
    def ollama(_request):
        return httpx.Response(200, json={"message": {"tool_calls": [call("calculate", {})] * 5}})

    with TestClient(create_app(transport=httpx.MockTransport(ollama))) as client:
        assert client.post("/chat", json={"message": "x"}, headers={"Origin": "https://example.org"}).status_code == 403
        assert client.post("/chat", json={"message": "x"}).status_code == 502
