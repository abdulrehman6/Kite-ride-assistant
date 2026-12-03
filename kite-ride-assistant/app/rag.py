"""RAG (light version): load -> chunk -> embed -> store in Qdrant -> retrieve.

Ingestion pipeline
    files in data/docs  ->  Documents  ->  chunks  ->  Ollama embeddings  ->  Qdrant
Query time
    question  ->  embedding  ->  top-k similar chunks  ->  given to the LLM as context

Qdrant runs here in "local mode": it is just a Python library that saves its data
in the folder data/qdrant. No separate server and no Docker are needed.
IMPORTANT: local mode lets only ONE program open that folder at a time.
"""
import uuid
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from app.config import settings
from app.llm import get_embeddings

COLLECTION = "knowledge_base"
SUPPORTED_SUFFIXES = {".txt", ".md"}


@lru_cache
def get_client() -> QdrantClient:
    settings.qdrant_dir.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_dir))


@lru_cache
def get_vectorstore() -> QdrantVectorStore:
    client = get_client()
    if not client.collection_exists(COLLECTION):
        # The vector size depends on the embedding model (768 for nomic-embed-text).
        size = len(get_embeddings().embed_query("dimension probe"))
        client.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=size, distance=Distance.COSINE),
        )
    return QdrantVectorStore(
        client=client, collection_name=COLLECTION, embedding=get_embeddings()
    )


def reset() -> None:
    """Close the Qdrant folder and forget the cached objects (used by tests)."""
    if get_client.cache_info().currsize:
        get_client().close()
    get_vectorstore.cache_clear()
    get_client.cache_clear()


def _splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )


def _upsert(docs: list[Document]) -> int:
    """Chunk documents and upsert them with deterministic ids.

    Qdrant ids must be integers or UUIDs, so we turn the readable name
    "pricing.md#3" into a UUID with uuid5. The same name always gives the same
    UUID, so re-ingesting a file overwrites its chunks instead of duplicating them.
    """
    chunks = _splitter().split_documents(docs)
    if not chunks:
        return 0
    counters: dict[str, int] = defaultdict(int)
    ids = []
    for chunk in chunks:
        source = chunk.metadata["source"]
        name = f"{source}#{counters[source]}"
        ids.append(str(uuid.uuid5(uuid.NAMESPACE_URL, name)))
        counters[source] += 1
    get_vectorstore().add_documents(chunks, ids=ids)
    return len(chunks)


def load_folder(folder: Path) -> list[Document]:
    docs = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="ignore")
            docs.append(Document(page_content=text, metadata={"source": path.name}))
    return docs


def ingest_folder(folder: Path | None = None) -> int:
    """Index every .txt/.md file in the folder. Returns the number of chunks."""
    return _upsert(load_folder(folder or settings.docs_dir))


def ingest_text(text: str, source: str) -> int:
    """Index a raw piece of text (e.g. from the API)."""
    return _upsert([Document(page_content=text, metadata={"source": source})])


def search(query: str, k: int | None = None) -> list[Document]:
    return get_vectorstore().similarity_search(query, k=k or settings.rag_top_k)


def count_chunks() -> int:
    get_vectorstore()  # makes sure the collection exists
    return get_client().count(COLLECTION, exact=True).count
