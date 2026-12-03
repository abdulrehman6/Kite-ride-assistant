"""Central configuration.

Every setting can be overridden with an environment variable, so the same code
runs on a laptop, in Docker, or on a server without edits (12-factor style).
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


class Settings:
    # --- Ollama -----------------------------------------------------------
    ollama_base_url: str = _env("OLLAMA_BASE_URL", "http://localhost:11434")
    # A model that supports tool calling: qwen2.5:7b, llama3.1:8b, qwen3:8b ...
    chat_model: str = _env("CHAT_MODEL", "qwen2.5:3b")
    embed_model: str = _env("EMBED_MODEL", "nomic-embed-text")
    temperature: float = float(_env("TEMPERATURE", "0.2"))

    # --- Storage ----------------------------------------------------------
    data_dir: Path = Path(_env("DATA_DIR", str(BASE_DIR / "data")))
    docs_dir: Path = Path(_env("DOCS_DIR", str(BASE_DIR / "data" / "docs")))
    qdrant_dir: Path = Path(_env("QDRANT_DIR", str(BASE_DIR / "data" / "qdrant")))
    sqlite_path: Path = Path(_env("SQLITE_PATH", str(BASE_DIR / "data" / "assistant.db")))

    # --- Behaviour --------------------------------------------------------
    max_history_messages: int = int(_env("MAX_HISTORY_MESSAGES", "20"))
    rag_top_k: int = int(_env("RAG_TOP_K", "4"))
    chunk_size: int = int(_env("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(_env("CHUNK_OVERLAP", "100"))
    # Caps agent <-> tool loops so a confused model can't spin forever.
    recursion_limit: int = int(_env("RECURSION_LIMIT", "15"))


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)
settings.docs_dir.mkdir(parents=True, exist_ok=True)
