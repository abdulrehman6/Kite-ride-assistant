"""FastAPI deployment layer.

Run:  uvicorn app.main:app --reload
Docs: http://localhost:8000/docs     Chat UI: http://localhost:8000
"""
import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel, Field

from app import rag
from app.assistant import Assistant
from app.config import settings

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: open DB connections and compile the graph once, reuse per request.
    app.state.assistant = Assistant.from_settings()
    yield
    app.state.assistant.close()


app = FastAPI(title="Kite Ride Assistant", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def get_assistant(request: Request) -> Assistant:
    return request.app.state.assistant


# ------------------------------------------------------------------ schemas
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    thread_id: str | None = Field(default=None, description="Omit to start a new conversation")
    user_id: str = "default"


class ChatResponse(BaseModel):
    reply: str
    route: str | None
    tools_used: list[str]
    thread_id: str


class IngestRequest(BaseModel):
    text: str | None = Field(default=None, description="Raw text to index. Omit to re-index data/docs.")
    source: str = "api-upload"


# ------------------------------------------------------------------ routes
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    try:
        tags = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=3).json()
        models = [m["name"] for m in tags.get("models", [])]
        ollama = "up"
    except Exception:  # noqa: BLE001
        models, ollama = [], "down"
    return {
        "status": "ok",
        "ollama": ollama,
        "chat_model": settings.chat_model,
        "chat_model_installed": any(m.startswith(settings.chat_model) for m in models),
        "embed_model_installed": any(m.startswith(settings.embed_model) for m in models),
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request):
    # Plain `def` (not async): FastAPI runs it in a thread pool, so the blocking
    # LLM call doesn't freeze the server for other users.
    thread_id = body.thread_id or str(uuid.uuid4())
    try:
        return get_assistant(request).chat(body.message, thread_id, body.user_id)
    except GraphRecursionError:
        raise HTTPException(422, "The agent got stuck in a tool loop. Try rephrasing.")
    except (httpx.ConnectError, ConnectionError):
        raise HTTPException(503, f"Cannot reach Ollama at {settings.ollama_base_url}. Is `ollama serve` running?")


@app.post("/api/chat/stream")
def chat_stream(body: ChatRequest, request: Request):
    """Server-Sent Events: one `data: {json}` line per event."""
    thread_id = body.thread_id or str(uuid.uuid4())
    assistant = get_assistant(request)

    def events():
        try:
            for event in assistant.stream(body.message, thread_id, body.user_id):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as exc:  # noqa: BLE001 - report errors inside the stream
            yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/api/threads/{thread_id}")
def thread_history(thread_id: str, request: Request):
    return {"thread_id": thread_id, "messages": get_assistant(request).history(thread_id)}


@app.get("/api/users/{user_id}/memories")
def list_memories(user_id: str, request: Request):
    return {"user_id": user_id, "memories": get_assistant(request).memories(user_id)}


@app.get("/api/users/{user_id}/tickets")
def list_tickets(user_id: str, request: Request):
    return {"user_id": user_id, "tickets": get_assistant(request).tickets(user_id)}


@app.delete("/api/users/{user_id}/memories")
def forget_memories(user_id: str, request: Request):
    return {"user_id": user_id, "deleted": get_assistant(request).forget(user_id)}


@app.post("/api/ingest")
def ingest(body: IngestRequest):
    try:
        if body.text:
            chunks = rag.ingest_text(body.text, body.source)
        else:
            chunks = rag.ingest_folder()
    except (httpx.ConnectError, ConnectionError):
        raise HTTPException(503, "Cannot reach Ollama for embeddings.")
    return {"chunks_indexed": chunks, "total_chunks": rag.count_chunks()}
