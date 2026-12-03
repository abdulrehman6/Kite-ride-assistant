"""Tests that run WITHOUT Ollama by swapping the LLM for a scripted fake.

Run:  pytest -q
"""
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

import app.graph as graph_module
from app.assistant import Assistant
from app.tools import calculator, estimate_ride_cost, get_current_time


class FakeToolModel(GenericFakeChatModel):
    """Fake chat model that accepts bind_tools and replays scripted replies."""

    def bind_tools(self, tools, **kwargs):
        return self


def make_assistant(monkeypatch, route: str, replies: list[AIMessage]) -> Assistant:
    fake = FakeToolModel(messages=iter(replies))
    monkeypatch.setattr(graph_module, "get_llm", lambda *a, **k: fake)
    monkeypatch.setattr(graph_module, "classify_route", lambda messages: route)
    return Assistant(InMemorySaver(), InMemoryStore())


# ---------------------------------------------------------------- tools
def test_calculator():
    assert calculator.invoke({"expression": "(12.5 * 4) / 2"}) == "25"
    assert calculator.invoke({"expression": "2 ** 10"}) == "1024"
    assert calculator.invoke({"expression": "__import__('os')"}).startswith("Error")


def test_current_time():
    assert "UTC" in get_current_time.invoke({"timezone": "UTC"})
    assert get_current_time.invoke({"timezone": "Mars/Base"}).startswith("Unknown")


def test_estimate_ride_cost():
    def cost(**kw):
        return estimate_ride_cost.invoke(kw)

    # pay as you go: $1.00 unlock + 20 min x $0.30
    assert "TOTAL: $7.00" in cost(vehicle="ebike", minutes=20)
    # + helmet $1.00
    assert "TOTAL: $5.00" in cost(vehicle="bike", minutes=30, helmet=True)
    # + outside-zone parking $5.00
    assert "TOTAL: $7.00" in cost(vehicle="bike", minutes=10, parked_outside_zone=True)
    # Day Pass: $9.00 + 15 min over 45 x $0.30 (no unlock fee)
    assert "TOTAL: $13.50" in cost(vehicle="ebike", minutes=60, plan="daypass")
    # Member: no unlock, first 30 min of a classic bike are free, then $0.10 per minute
    assert "TOTAL: $2.00" in cost(vehicle="bike", minutes=50, plan="member")
    # Member e-bike: $0.24 per minute, helmet is free
    assert "TOTAL: $4.80" in cost(vehicle="ebike", minutes=20, plan="member", helmet=True)
    # Wrong input gives a message, not a crash
    assert "does not cover" in cost(vehicle="scooter", minutes=10, plan="daypass")
    assert cost(vehicle="car", minutes=5).startswith("Unknown vehicle")
    assert cost(vehicle="bike", minutes=5, plan="gold").startswith("Unknown plan")
    assert cost(vehicle="bike", minutes=0).startswith("minutes must be")


def test_rag_roundtrip_with_qdrant(monkeypatch, tmp_path):
    """Real Qdrant (local mode, in a temp folder) with fake embeddings - no Ollama needed."""
    from langchain_core.embeddings import DeterministicFakeEmbedding

    import app.rag as rag

    monkeypatch.setattr(rag.settings, "qdrant_dir", tmp_path / "qdrant")
    monkeypatch.setattr(rag, "get_embeddings", lambda: DeterministicFakeEmbedding(size=32))
    rag.reset()
    try:
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "helmets.md").write_text("A helmet costs one dollar per ride.")
        assert rag.ingest_folder(docs) == 1
        assert rag.ingest_folder(docs) == 1  # same ids: overwritten, not duplicated
        assert rag.count_chunks() == 1
        hits = rag.search("helmet", k=1)
        assert hits[0].metadata["source"] == "helmets.md"
    finally:
        rag.reset()


# ---------------------------------------------------------------- graph
def test_billing_agent_uses_calculator(monkeypatch):
    assistant = make_assistant(
        monkeypatch,
        "billing",
        [
            AIMessage("", tool_calls=[{"name": "calculator", "args": {"expression": "21*2"}, "id": "c1"}]),
            AIMessage("The answer is 42."),
        ],
    )
    out = assistant.chat("what is 21*2?", thread_id="t1", user_id="u1")
    assert out["route"] == "billing"
    assert out["tools_used"] == ["calculator"]
    assert out["reply"] == "The answer is 42."


def test_long_term_memory_across_threads(monkeypatch):
    assistant = make_assistant(
        monkeypatch,
        "chat",
        [
            AIMessage("", tool_calls=[{"name": "remember_fact", "args": {"fact": "User's name is Sara"}, "id": "m1"}]),
            AIMessage("Nice to meet you, Sara!"),
            AIMessage("Your name is Sara."),
        ],
    )
    assistant.chat("Hi, I'm Sara", thread_id="thread-a", user_id="sara")
    assert assistant.memories("sara") == ["User's name is Sara"]
    assert assistant.memories("someone-else") == []

    # A brand-new thread still gets the long-term memory loaded into state.
    assistant.chat("What's my name?", thread_id="thread-b", user_id="sara")
    state = assistant.graph.get_state({"configurable": {"thread_id": "thread-b"}})
    assert state.values["memories"] == ["User's name is Sara"]


def test_memory_with_real_sqlite(monkeypatch, tmp_path):
    """Same flow on the real SQLite checkpointer + store (regression: shared connection)."""
    from app.memory import open_persistence

    fake = FakeToolModel(
        messages=iter(
            [
                AIMessage("", tool_calls=[{"name": "remember_fact", "args": {"fact": "Likes tea"}, "id": "m1"}]),
                AIMessage("Noted!"),
            ]
        )
    )
    monkeypatch.setattr(graph_module, "get_llm", lambda *a, **k: fake)
    monkeypatch.setattr(graph_module, "classify_route", lambda messages: "chat")
    checkpointer, store, conns = open_persistence(tmp_path / "test.db")
    assistant = Assistant(checkpointer, store, conns)
    try:
        assert assistant.chat("I like tea", thread_id="t", user_id="u")["reply"] == "Noted!"
        assert assistant.memories("u") == ["Likes tea"]
        assert [m["content"] for m in assistant.history("t")] == ["I like tea", "Noted!"]
    finally:
        assistant.close()


def test_short_term_memory_per_thread(monkeypatch):
    assistant = make_assistant(monkeypatch, "chat", [AIMessage("one"), AIMessage("two")])
    assistant.chat("first", thread_id="t", user_id="u")
    assistant.chat("second", thread_id="t", user_id="u")
    history = assistant.history("t")
    assert [m["content"] for m in history] == ["first", "one", "second", "two"]
    assert assistant.history("other-thread") == []


def test_streaming_events(monkeypatch):
    assistant = make_assistant(monkeypatch, "chat", [AIMessage("hello there")])
    events = list(assistant.stream("hi", thread_id="s", user_id="u"))
    assert events[0] == {"type": "route", "route": "chat"}
    assert "".join(e["content"] for e in events if e["type"] == "token") == "hello there"
    assert events[-1]["type"] == "done"


def test_ticket_agent_creates_ticket_per_user(monkeypatch):
    assistant = make_assistant(
        monkeypatch,
        "ticket",
        [
            AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "create_support_ticket",
                        "args": {"subject": "Scooter will not unlock", "details": "QR code scans but the lock stays closed", "priority": "urgent"},
                        "id": "t1",
                    }
                ],
            ),
            AIMessage("I opened ticket KT-1001 for you."),
        ],
    )
    out = assistant.chat("The scooter will not unlock", thread_id="t1", user_id="sara")
    assert out["route"] == "ticket"
    assert out["tools_used"] == ["create_support_ticket"]

    tickets = assistant.tickets("sara")
    assert [t["number"] for t in tickets] == ["KT-1001"]
    assert tickets[0]["priority"] == "urgent" and tickets[0]["status"] == "open"
    # Another user never sees Sara's tickets.
    assert assistant.tickets("ali") == []
