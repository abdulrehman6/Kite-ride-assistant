"""Service layer: the one object the API and the CLI talk to.

Keeping this separate from FastAPI means the same assistant can be used from a
web server, a terminal, a Slack bot or a test, without changing the graph.
"""
from collections.abc import Iterator

from langchain_core.messages import AIMessage, HumanMessage

from app.config import settings
from app.graph import AGENTS, build_graph
from app.memory import TICKET_NAMESPACE, delete_user_memories, get_user_memories, open_persistence


class Assistant:
    def __init__(self, checkpointer, store, conns=()):
        self.graph = build_graph(checkpointer=checkpointer, store=store)
        self.store = store
        self._conns = list(conns)

    @classmethod
    def from_settings(cls) -> "Assistant":
        checkpointer, store, conns = open_persistence()
        return cls(checkpointer, store, conns)

    def close(self) -> None:
        for conn in self._conns:
            conn.close()

    @staticmethod
    def _config(thread_id: str, user_id: str) -> dict:
        return {
            "configurable": {"thread_id": thread_id, "user_id": user_id},
            "recursion_limit": settings.recursion_limit,
        }

    # ------------------------------------------------------------ chat
    def chat(self, message: str, thread_id: str, user_id: str) -> dict:
        result = self.graph.invoke(
            {"messages": [HumanMessage(message)]}, self._config(thread_id, user_id)
        )
        messages = result["messages"]
        # Everything after the last human message was produced in this turn.
        start = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        tools_used = [
            call["name"]
            for m in messages[start:]
            if isinstance(m, AIMessage)
            for call in m.tool_calls
        ]
        return {
            "reply": messages[-1].content,
            "route": result.get("route"),
            "tools_used": tools_used,
            "thread_id": thread_id,
        }

    def stream(self, message: str, thread_id: str, user_id: str) -> Iterator[dict]:
        """Yield events: route -> tool* -> token* -> done."""
        inputs = {"messages": [HumanMessage(message)]}
        for mode, payload in self.graph.stream(
            inputs, self._config(thread_id, user_id), stream_mode=["updates", "messages"]
        ):
            if mode == "updates":
                for node, update in payload.items():
                    if not isinstance(update, dict):
                        continue
                    if node == "supervisor":
                        yield {"type": "route", "route": update["route"]}
                    elif node.endswith("_tools"):
                        for m in update.get("messages", []):
                            yield {"type": "tool", "name": m.name}
            else:  # "messages": LLM tokens as they are generated
                chunk, meta = payload
                if meta.get("langgraph_node") in AGENTS and isinstance(chunk.content, str) and chunk.content:
                    yield {"type": "token", "content": chunk.content}
        yield {"type": "done", "thread_id": thread_id}

    # ------------------------------------------------------------ inspection
    def history(self, thread_id: str) -> list[dict]:
        state = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        out = []
        for m in state.values.get("messages", []):
            if isinstance(m, HumanMessage):
                out.append({"role": "user", "content": m.content})
            elif isinstance(m, AIMessage) and m.content:
                out.append({"role": "assistant", "content": m.content, "agent": m.name})
        return out

    def memories(self, user_id: str) -> list[str]:
        return get_user_memories(self.store, user_id)

    def tickets(self, user_id: str) -> list[dict]:
        items = self.store.search((TICKET_NAMESPACE, user_id), limit=100)
        return sorted((i.value for i in items), key=lambda t: t["number"])

    def forget(self, user_id: str) -> int:
        return delete_user_memories(self.store, user_id)
