"""
Retriever Module for RAG Chatbot Project.

This module handles the retrieval phase of the RAG pipeline:
- Queries the vector database with user questions
- Formats retrieved context for LLM input
- Implements retrieval quality assessment

Functions:
    - retrieve_context: Get relevant context for a query
    - format_context: Format retrieved chunks for LLM
    - assess_retrieval_quality: Evaluate retrieval performance
"""

import logging
from typing import Dict, List, Tuple
from embedding_manager import retrieve_similar_chunks
from config import TOP_K_RETRIEVAL, SIMILARITY_THRESHOLD

# Configure logging
logger = logging.getLogger(__name__)


def retrieve_context(
    query: str, top_k: int = TOP_K_RETRIEVAL
) -> List[Dict]:
    """
    Retrieve relevant context for a user query.

    Args:
        query: User query string.
        top_k: Number of top results to retrieve.

    Returns:
        List[Dict]: List of retrieved chunks with metadata.
    """
    logger.info("Retrieving context for query: %s", query[:100])

    try:
        # Query vector database
        retrieved_chunks = retrieve_similar_chunks(query, top_k)

        logger.info("Retrieved %d context chunks", len(retrieved_chunks))

        # Log retrieval details
        for i, chunk in enumerate(retrieved_chunks, 1):
            logger.debug(
                "Chunk %d: Source=%s, Distance=%.4f",
                i,
                chunk["metadata"].get("source", "unknown"),
                chunk["distance"],
            )

        return retrieved_chunks

    except Exception as e:
        logger.error("Failed to retrieve context: %s", str(e))
        raise


def format_context(retrieved_chunks: List[Dict]) -> str:
    """
    Format retrieved chunks into a context string for LLM input.

    Args:
        retrieved_chunks: List of retrieved chunks.

    Returns:
        str: Formatted context string.
    """
    logger.debug("Formatting context from %d chunks",
                 len(retrieved_chunks))

    if not retrieved_chunks:
        logger.warning("No chunks to format")
        return ""

    context_parts = ["Retrieved Context:\n"]
    context_parts.append("=" * 70 + "\n")

    for i, chunk in enumerate(retrieved_chunks, 1):
        source = chunk["metadata"].get("source", "Unknown")
        source_type = chunk["metadata"].get("source_type", "unknown")
        distance = chunk["distance"]

        header = (
            f"[{i}] Source: {source} ({source_type}) "
            f"[Relevance Score: {1 - distance:.4f}]\n"
        )
        context_parts.append(header)
        context_parts.append("-" * 70 + "\n")
        context_parts.append(chunk["content"])
        context_parts.append("\n" + "=" * 70 + "\n")

    formatted_context = "".join(context_parts)
    logger.debug("Formatted context length: %d characters",
                 len(formatted_context))
    return formatted_context


def assess_retrieval_quality(
    retrieved_chunks: List[Dict],
) -> Dict:
    """
    Assess the quality of retrieval results.

    Args:
        retrieved_chunks: List of retrieved chunks.

    Returns:
        Dict: Quality assessment metrics.
    """
    logger.debug("Assessing retrieval quality")

    if not retrieved_chunks:
        logger.warning("No chunks to assess")
        return {
            "total_chunks": 0,
            "avg_relevance_score": 0.0,
            "high_relevance_count": 0,
            "quality_status": "no_results",
        }

    # Calculate metrics
    distances = [chunk["distance"] for chunk in retrieved_chunks]
    relevance_scores = [1 - d for d in distances]

    avg_relevance = sum(relevance_scores) / len(relevance_scores)
    high_relevance_count = sum(
        1 for score in relevance_scores if score > SIMILARITY_THRESHOLD
    )

    # Determine quality status
    if avg_relevance > 0.7:
        quality_status = "excellent"
    elif avg_relevance > 0.5:
        quality_status = "good"
    elif avg_relevance > 0.3:
        quality_status = "moderate"
    else:
        quality_status = "poor"

    assessment = {
        "total_chunks": len(retrieved_chunks),
        "avg_relevance_score": avg_relevance,
        "high_relevance_count": high_relevance_count,
        "quality_status": quality_status,
    }

    logger.info("Retrieval quality assessment: %s", assessment)
    return assessment


def get_sources_from_context(retrieved_chunks: List[Dict]) -> List[str]:
    """
    Extract unique sources from retrieved chunks.

    Args:
        retrieved_chunks: List of retrieved chunks.

    Returns:
        List[str]: List of unique source names.
    """
    sources = set()
    for chunk in retrieved_chunks:
        source = chunk["metadata"].get("source", "Unknown")
        sources.add(source)

    return sorted(list(sources))
