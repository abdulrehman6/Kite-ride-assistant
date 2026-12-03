"""Index the documents in data/docs into the vector database.

Usage:  python -m app.ingest
"""
from app import rag
from app.config import settings

if __name__ == "__main__":
    print(f"Indexing files from {settings.docs_dir} ...")
    n = rag.ingest_folder()
    print(f"Indexed {n} chunks. Collection now holds {rag.count_chunks()} chunks.")
