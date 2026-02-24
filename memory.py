"""
memory.py — ChromaDB vector store + sentence-transformers embeddings.

All user entries are chunked, embedded locally using all-MiniLM-L6-v2,
and stored in a persistent ChromaDB collection. This enables semantic
similarity search (RAG) without any cloud embedding API calls.

The model (~90 MB) is downloaded automatically on first run via
sentence-transformers / HuggingFace Hub.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import chromadb
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

CHROMA_PATH = Path("chroma_db")
EMBED_MODEL  = "all-MiniLM-L6-v2"
COLLECTION   = "second_brain"

# Chunk settings — shorter chunks = more precise retrieval
CHUNK_WORDS   = 150
OVERLAP_WORDS = 25

# Module-level singletons (lazy-initialised)
_model:      Optional[SentenceTransformer] = None
_collection: Optional[chromadb.Collection] = None


# ---------------------------------------------------------------------------
# Lazy initialisation
# ---------------------------------------------------------------------------

def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        logger.info("Loading sentence-transformer model '%s' …", EMBED_MODEL)
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def _get_collection() -> chromadb.Collection:
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        _collection = client.get_or_create_collection(
            name=COLLECTION,
            metadata={"hnsw:space": "cosine"},   # cosine works well for MiniLM
        )
    return _collection


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

def _chunk_text(text: str) -> list[str]:
    """
    Split text into overlapping word-level chunks.
    Keeps semantic context intact across chunk boundaries.
    """
    words = text.split()
    if len(words) <= CHUNK_WORDS:
        return [text]

    chunks = []
    step = CHUNK_WORDS - OVERLAP_WORDS
    for i in range(0, len(words), step):
        chunk = " ".join(words[i : i + CHUNK_WORDS])
        chunks.append(chunk)
        if i + CHUNK_WORDS >= len(words):
            break

    return chunks


def _embed(text: str) -> list[float]:
    model = _get_model()
    return model.encode(text, convert_to_tensor=False, normalize_embeddings=True).tolist()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def add_entry(
    entry_id: int,
    content: str,
    source_type: str,
    tags: list,
    created_at: str,
) -> None:
    """
    Chunk an entry, embed each chunk, and upsert into ChromaDB.
    Using upsert means re-running won't create duplicates.
    """
    col    = _get_collection()
    chunks = _chunk_text(content)

    ids        = []
    embeddings = []
    documents  = []
    metadatas  = []

    for i, chunk in enumerate(chunks):
        ids.append(f"entry_{entry_id}_chunk_{i}")
        embeddings.append(_embed(chunk))
        documents.append(chunk)
        metadatas.append({
            "entry_id":    str(entry_id),
            "source_type": source_type,
            "tags":        json.dumps(tags),
            "created_at":  created_at,
            "chunk_index": i,
        })

    col.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
    logger.debug("Upserted %d chunk(s) for entry %d", len(chunks), entry_id)


def query_memories(query: str, n_results: int = 8) -> list[dict]:
    """
    Return the top-k most semantically similar memory chunks.
    Each result includes the chunk text, its metadata, and a relevance score.
    """
    col   = _get_collection()
    count = col.count()

    if count == 0:
        return []

    k = min(n_results, count)
    query_embedding = _embed(query)

    results = col.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    memories = []
    if results and results["documents"]:
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            memories.append({
                "content":   doc,
                "metadata":  meta,
                "relevance": round(1.0 - dist, 4),   # cosine: 1 = identical
            })

    return memories


def delete_entry(entry_id: int) -> None:
    """Remove all chunks belonging to a given entry."""
    col = _get_collection()
    col.delete(where={"entry_id": str(entry_id)})


def collection_count() -> int:
    return _get_collection().count()
