"""
RAG Pipeline - Connects to the existing RAG Chatbot's ChromaDB vector store.
Provides semantic search over the pre-built knowledge base (PDFs + audio transcripts).
"""

import logging
from typing import List, Dict

import chromadb
from sentence_transformers import SentenceTransformer

from config import (
    VECTOR_DB_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    TOP_K_RETRIEVAL,
    SIMILARITY_THRESHOLD,
)

logger = logging.getLogger(__name__)

_embedding_model = None
_collection = None


def get_embedding_model() -> SentenceTransformer:
    """Lazy-load and cache the embedding model (singleton)."""
    global _embedding_model
    if _embedding_model is None:
        logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model


def get_collection():
    """Connect to the existing ChromaDB collection (singleton)."""
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
        _collection = client.get_collection(name=COLLECTION_NAME)
        logger.info(
            "Connected to collection '%s' with %d vectors",
            COLLECTION_NAME,
            _collection.count(),
        )
    return _collection


def search_knowledge_base(
    query: str, top_k: int = TOP_K_RETRIEVAL
) -> List[Dict]:
    """Search the knowledge base using semantic similarity.

    Returns a list of chunk dicts sorted by relevance (descending).
    Only chunks above SIMILARITY_THRESHOLD are included.
    """
    model = get_embedding_model()
    collection = get_collection()

    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for i in range(len(results["ids"][0])):
        relevance = 1 - results["distances"][0][i]
        if relevance >= SIMILARITY_THRESHOLD:
            chunks.append(
                {
                    "id": results["ids"][0][i],
                    "content": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "relevance": round(relevance, 4),
                }
            )

    chunks.sort(key=lambda x: x["relevance"], reverse=True)
    logger.info(
        "Retrieved %d relevant chunks for query: '%s...'",
        len(chunks),
        query[:50],
    )
    return chunks


def format_context(chunks: List[Dict]) -> str:
    """Format retrieved chunks into a context string for the LLM."""
    if not chunks:
        return "No relevant context found in the knowledge base."

    parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk["metadata"].get("source", "unknown")
        source_type = chunk["metadata"].get("source_type", "unknown")
        relevance = chunk["relevance"]
        parts.append(
            f"[{i}] Source: {source} ({source_type}) "
            f"[Relevance: {relevance:.4f}]\n{chunk['content']}"
        )
    return "\n\n---\n\n".join(parts)


def assess_retrieval_quality(chunks: List[Dict]) -> Dict:
    """Assess the quality of retrieval results."""
    if not chunks:
        return {
            "total_chunks": 0,
            "avg_relevance": 0,
            "high_relevance_count": 0,
            "quality": "no_results",
        }

    relevances = [c["relevance"] for c in chunks]
    avg_rel = sum(relevances) / len(relevances)
    high_rel = sum(1 for r in relevances if r > 0.7)

    if avg_rel > 0.7:
        quality = "excellent"
    elif avg_rel > 0.5:
        quality = "good"
    elif avg_rel > 0.3:
        quality = "moderate"
    else:
        quality = "poor"

    return {
        "total_chunks": len(chunks),
        "avg_relevance": round(avg_rel, 4),
        "high_relevance_count": high_rel,
        "quality": quality,
    }
