"""Knowledge-base retrieval with ChromaDB (local embeddings, no API calls)."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path


def split_markdown(path: Path) -> list[dict]:
    """One chunk per '## ' section, prefixed with the document title for better matching."""
    text = path.read_text(encoding="utf-8")
    title_match = re.search(r"^# (.+)$", text, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else path.stem
    chunks = []
    for i, section in enumerate(re.split(r"^## ", text, flags=re.MULTILINE)[1:]):
        heading, _, body = section.partition("\n")
        body = body.strip()
        if body:
            chunks.append({
                "id": f"{path.stem}-{i}",
                "source": f"{path.name} › {heading.strip()}",
                "text": f"{title} — {heading.strip()}: {body}",
            })
    return chunks


class Retriever:
    def __init__(self, docs_dir: Path, persist_dir: Path):
        import chromadb

        chunks = [c for f in sorted(Path(docs_dir).glob("*.md"))
                  if not f.name.startswith("._") for c in split_markdown(f)]
        # The collection name changes whenever the documents change, so edits are re-indexed.
        digest = hashlib.sha1("".join(c["text"] for c in chunks).encode()).hexdigest()[:10]
        client = chromadb.PersistentClient(path=str(persist_dir))
        self._col = client.get_or_create_collection(f"kb_{digest}", metadata={"hnsw:space": "cosine"})
        if self._col.count() == 0 and chunks:
            self._col.add(
                ids=[c["id"] for c in chunks],
                documents=[c["text"] for c in chunks],
                metadatas=[{"source": c["source"]} for c in chunks],
            )

    def search(self, query: str, k: int = 3) -> list[dict]:
        count = self._col.count()
        if count == 0:
            return []
        res = self._col.query(query_texts=[query], n_results=min(k, count))
        return [
            {"text": doc, "source": meta["source"], "score": round(1 - dist, 3)}
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]
