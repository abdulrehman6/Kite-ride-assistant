"""Memory systems.

Short-term memory  = the conversation of one thread. Saved after every step by
                     the LangGraph *checkpointer* (SQLite), keyed by thread_id.
Long-term memory   = facts about a user that survive across threads. Saved in
                     the LangGraph *store* (SQLite), keyed by user_id.
"""
import sqlite3

from langchain_core.messages import BaseMessage, trim_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.base import BaseStore
from langgraph.store.sqlite import SqliteStore

from app.config import settings

MEMORY_NAMESPACE = "memories"
TICKET_NAMESPACE = "tickets"


def open_persistence(path=None) -> tuple[SqliteSaver, SqliteStore, list[sqlite3.Connection]]:
    """Create the checkpointer (short-term) and store (long-term) in one SQLite file.

    Each gets its OWN connection: they manage transactions differently, and
    sharing one connection fails with "cannot start a transaction within a
    transaction" the first time a tool writes a memory mid-run.
    """
    db = str(path or settings.sqlite_path)
    saver_conn = sqlite3.connect(db, check_same_thread=False)
    checkpointer = SqliteSaver(saver_conn)
    checkpointer.setup()
    # The store issues its own BEGIN/COMMIT, so turn off Python's implicit transactions.
    store_conn = sqlite3.connect(db, check_same_thread=False, isolation_level=None)
    store = SqliteStore(store_conn)
    store.setup()
    return checkpointer, store, [saver_conn, store_conn]


def get_user_memories(store: BaseStore, user_id: str, limit: int = 20) -> list[str]:
    items = store.search((MEMORY_NAMESPACE, user_id), limit=limit)
    return [item.value["fact"] for item in items]


def delete_user_memories(store: BaseStore, user_id: str) -> int:
    items = store.search((MEMORY_NAMESPACE, user_id), limit=1000)
    for item in items:
        store.delete((MEMORY_NAMESPACE, user_id), item.key)
    return len(items)


def trim_history(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Keep only the most recent messages so the prompt fits the context window.

    start_on="human" guarantees we never cut between an AI tool call and its
    ToolMessage result (models reject that).
    """
    return trim_messages(
        messages,
        strategy="last",
        token_counter=len,  # count messages, not tokens - simple and model-agnostic
        max_tokens=settings.max_history_messages,
        start_on="human",
        include_system=False,
    )
