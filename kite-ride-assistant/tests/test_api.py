"""API smoke tests (no Ollama needed)."""
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

import app.graph as graph_module
from app.assistant import Assistant
from app.main import app
from tests.test_assistant import FakeToolModel


def test_health_and_chat(monkeypatch):
    fake = FakeToolModel(messages=iter([AIMessage("Hi from the fake model")]))
    monkeypatch.setattr(graph_module, "get_llm", lambda *a, **k: fake)
    monkeypatch.setattr(graph_module, "classify_route", lambda messages: "chat")

    with TestClient(app) as client:
        client.app.state.assistant = Assistant(InMemorySaver(), InMemoryStore())

        health = client.get("/api/health").json()
        assert health["status"] == "ok"

        res = client.post("/api/chat", json={"message": "hello", "user_id": "u"})
        assert res.status_code == 200
        body = res.json()
        assert body["reply"] == "Hi from the fake model"
        assert body["route"] == "chat"

        history = client.get(f"/api/threads/{body['thread_id']}").json()
        assert len(history["messages"]) == 2

        assert client.get("/").status_code == 200
