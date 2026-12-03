r"""Show what is saved in the Qdrant vector database.

Run:  .\.venv\Scripts\python show_qdrant.py
STOP the server first (Ctrl + C). Qdrant local mode lets only one program open
the data/qdrant folder at a time.
"""
from qdrant_client import QdrantClient

client = QdrantClient(path="data/qdrant")
name = "knowledge_base"

print(f"Total chunks saved: {client.count(name, exact=True).count}\n")

points, _ = client.scroll(name, limit=100, with_payload=True, with_vectors=True)

for p in points:
    meta = p.payload.get("metadata", {})
    text = p.payload.get("page_content", "")
    print("=" * 60)
    print(f"Point ID : {p.id}")
    print(f"Source   : {meta.get('source')}")
    print(f"Text     : {text[:200]}...")
    print(f"Vector   : {len(p.vector)} numbers")
    print(f"First 5  : {[round(float(x), 4) for x in p.vector[:5]]}")
client.close()
