"""
Embedding Manager Module for RAG Chatbot Project.

This module handles embeddings and vector database operations:
- Generate embeddings using sentence-transformers
- Store embeddings in ChromaDB
- Retrieve similar embeddings based on queries

Functions:
    - create_embeddings: Generate embeddings for text chunks
    - init_vector_db: Initialize ChromaDB collection
    - add_embeddings_to_db: Add embeddings to vector database
    - retrieve_similar_chunks: Query vector database
"""

import logging
from typing import Dict, List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
from config import (
    EMBEDDING_MODEL,
    VECTOR_DB_TYPE,
    CHROMA_COLLECTION_NAME,
    CHROMA_PERSIST_DIRECTORY,
    TOP_K_RETRIEVAL,
    SIMILARITY_THRESHOLD,
)

# Configure logging
logger = logging.getLogger(__name__)

# Global variable for embedding model
embedding_model = None

# Global variable for vector database
vector_db_client = None
vector_db_collection = None


def load_embedding_model() -> SentenceTransformer:
    """
    Load the sentence-transformers embedding model.

    Returns:
        SentenceTransformer: Loaded embedding model.

    Raises:
        Exception: If model loading fails.
    """
    global embedding_model
    if embedding_model is not None:
        return embedding_model

    logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
    try:
        embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        logger.info("Embedding model loaded successfully")
        return embedding_model
    except Exception as e:
        logger.error("Failed to load embedding model: %s", str(e))
        raise


def create_embeddings(texts: List[str]) -> np.ndarray:
    """
    Generate embeddings for a list of texts.

    Args:
        texts: List of text strings to embed.

    Returns:
        np.ndarray: Array of embeddings (shape: [len(texts), embedding_dim]).

    Raises:
        Exception: If embedding generation fails.
    """
    logger.info("Generating embeddings for %d texts", len(texts))
    try:
        model = load_embedding_model()
        embeddings = model.encode(texts, show_progress_bar=True)
        logger.info(
            "Successfully generated embeddings (shape: %s)",
            embeddings.shape,
        )
        return embeddings
    except Exception as e:
        logger.error("Failed to generate embeddings: %s", str(e))
        raise


def init_vector_db() -> chromadb.Collection:
    """
    Initialize ChromaDB collection for storing embeddings.

    Returns:
        chromadb.Collection: ChromaDB collection object.

    Raises:
        Exception: If database initialization fails.
    """
    global vector_db_client, vector_db_collection

    logger.info("Initializing ChromaDB")
    logger.info("Collection name: %s", CHROMA_COLLECTION_NAME)
    logger.info("Persist directory: %s", CHROMA_PERSIST_DIRECTORY)

    try:
        # Initialize Chroma client with persistence
        vector_db_client = chromadb.PersistentClient(
            path=CHROMA_PERSIST_DIRECTORY,
        )

        # Get or create collection
        vector_db_collection = (
            vector_db_client.get_or_create_collection(
                name=CHROMA_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        )

        logger.info(
            "ChromaDB initialized successfully. Collection: %s",
            CHROMA_COLLECTION_NAME,
        )
        return vector_db_collection

    except Exception as e:
        logger.error("Failed to initialize ChromaDB: %s", str(e))
        raise


def add_embeddings_to_db(chunks: List[Dict]) -> int:
    """
    Add text chunks and their embeddings to the vector database.

    Args:
        chunks: List of chunk dictionaries containing content and metadata.

    Returns:
        int: Number of chunks added to database.

    Raises:
        Exception: If adding to database fails.
    """
    logger.info("=" * 70)
    logger.info("STARTING VECTOR DATABASE POPULATION")
    logger.info("=" * 70)

    global vector_db_collection

    try:
        # Initialize database if not already done
        if vector_db_collection is None:
            init_vector_db()

        # Extract texts and metadata
        texts = [chunk["content"] for chunk in chunks]
        ids = [chunk["id"] for chunk in chunks]

        # Create metadata for each chunk
        metadatas = []
        for chunk in chunks:
            metadata = {
                "source": chunk["source"],
                "source_type": chunk["source_type"],
                "chunk_index": str(chunk["chunk_index"]),
                "total_chunks": str(chunk["total_chunks"]),
            }
            metadatas.append(metadata)

        # Generate embeddings
        logger.info("Generating embeddings for %d chunks", len(texts))
        embeddings = create_embeddings(texts)

        # Convert embeddings to list format for ChromaDB
        embeddings_list = embeddings.tolist()

        # Add to ChromaDB
        logger.info("Adding embeddings to ChromaDB collection")
        vector_db_collection.add(
            ids=ids,
            embeddings=embeddings_list,
            metadatas=metadatas,
            documents=texts,
        )

        logger.info("=" * 70)
        logger.info("VECTOR DATABASE POPULATION COMPLETED")
        logger.info("Total chunks added: %d", len(chunks))
        logger.info("=" * 70)

        return len(chunks)

    except Exception as e:
        logger.error("Failed to add embeddings to database: %s", str(e))
        raise


def retrieve_similar_chunks(
    query: str, top_k: int = TOP_K_RETRIEVAL
) -> List[Dict]:
    """
    Retrieve the most similar chunks from the vector database.

    Args:
        query: User query string.
        top_k: Number of top results to retrieve.

    Returns:
        List[Dict]: List of retrieved chunks with metadata and scores.

    Raises:
        Exception: If retrieval fails.
    """
    global vector_db_collection

    logger.debug("Retrieving similar chunks for query: %s", query[:100])

    try:
        # Initialize database if not already done
        if vector_db_collection is None:
            init_vector_db()

        # Generate embedding for query
        logger.debug("Generating embedding for query")
        query_embedding = create_embeddings([query])[0].tolist()

        # Query ChromaDB
        logger.debug("Querying ChromaDB for top %d similar chunks", top_k)
        results = vector_db_collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

        # Parse results
        retrieved_chunks = []
        if results and results["ids"] and len(results["ids"]) > 0:
            for i, chunk_id in enumerate(results["ids"][0]):
                chunk_data = {
                    "id": chunk_id,
                    "content": results["documents"][0][i]
                    if results["documents"]
                    else "",
                    "metadata": results["metadatas"][0][i]
                    if results["metadatas"]
                    else {},
                    "distance": results["distances"][0][i]
                    if results["distances"]
                    else 1.0,
                }
                retrieved_chunks.append(chunk_data)

        logger.debug(
            "Retrieved %d chunks for query", len(retrieved_chunks)
        )
        return retrieved_chunks

    except Exception as e:
        logger.error("Failed to retrieve similar chunks: %s", str(e))
        raise


def get_collection_info() -> Dict:
    """
    Get information about the current collection.

    Returns:
        Dict: Collection information (count, etc.).
    """
    global vector_db_collection

    try:
        if vector_db_collection is None:
            return {"status": "not_initialized"}

        count = vector_db_collection.count()
        info = {
            "collection_name": CHROMA_COLLECTION_NAME,
            "total_vectors": count,
            "embedding_dimension": 384,  # MiniLM dimension
        }
        logger.info("Collection info: %s", info)
        return info
    except Exception as e:
        logger.error("Failed to get collection info: %s", str(e))
        raise
