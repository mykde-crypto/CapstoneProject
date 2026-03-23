"""
Text Processor Module for RAG Chatbot Project.

This module handles text chunking and preprocessing:
- Splits text into semantically meaningful chunks
- Maintains chunk metadata (source, chunk number, etc.)
- Supports overlapping windows for context preservation

Functions:
    - chunk_text: Split text into smaller chunks
    - preprocess_chunks: Clean and prepare chunks
    - create_chunked_knowledge_base: Process entire knowledge base
"""

import logging
import re
from typing import Dict, List, Tuple
import tiktoken
from config import CHUNK_SIZE, CHUNK_OVERLAP, CHUNK_SEPARATORS

# Configure logging
logger = logging.getLogger(__name__)

# Initialize tokenizer for token counting
try:
    tokenizer = tiktoken.encoding_for_model("gpt-3.5-turbo")
except Exception as e:
    logger.warning("Could not load GPT tokenizer, using approximate counting")
    tokenizer = None


def count_tokens(text: str) -> int:
    """
    Count approximate number of tokens in text.

    Args:
        text: Input text to count tokens for.

    Returns:
        int: Approximate number of tokens.
    """
    if tokenizer:
        try:
            return len(tokenizer.encode(text))
        except Exception as e:
            logger.warning("Error counting tokens: %s", str(e))
    # Fallback: rough approximation (1 token ≈ 4 characters)
    return len(text) // 4


def split_text(
    text: str, max_chunk_size: int = CHUNK_SIZE
) -> List[str]:
    """
    Split text into chunks of approximately max_chunk_size tokens.

    Uses a hierarchical approach: tries to split by paragraph first,
    then by sentence, then by word, ensuring semantic coherence.

    Args:
        text: Text to split.
        max_chunk_size: Target chunk size in tokens.

    Returns:
        List[str]: List of text chunks.
    """
    logger.debug("Starting text splitting with chunk size: %d tokens",
                 max_chunk_size)

    # Remove excessive whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Try different separators in order
    chunks = [text]
    for separator in CHUNK_SEPARATORS:
        new_chunks = []
        for chunk in chunks:
            if count_tokens(chunk) < max_chunk_size:
                new_chunks.append(chunk)
            else:
                split_chunks = chunk.split(separator)
                good_chunks = []
                for sub_chunk in split_chunks:
                    if count_tokens(sub_chunk) < max_chunk_size:
                        good_chunks.append(sub_chunk)
                    else:
                        if good_chunks:
                            new_chunks.append(separator.join(good_chunks))
                            good_chunks = []
                        new_chunks.append(sub_chunk)
                if good_chunks:
                    new_chunks.append(separator.join(good_chunks))
        chunks = new_chunks

    # Filter out empty chunks
    chunks = [c.strip() for c in chunks if c.strip()]

    logger.debug("Text split into %d chunks", len(chunks))
    return chunks


def chunk_text_with_overlap(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap_size: int = CHUNK_OVERLAP,
) -> List[str]:
    """
    Split text into overlapping chunks.

    Args:
        text: Text to split.
        chunk_size: Target chunk size in tokens.
        overlap_size: Number of overlapping tokens between chunks.

    Returns:
        List[str]: List of overlapping text chunks.
    """
    logger.debug(
        "Chunking text with size=%d tokens, overlap=%d tokens",
        chunk_size,
        overlap_size,
    )

    # First do semantic splitting
    base_chunks = split_text(text, chunk_size)

    if not base_chunks:
        logger.warning("No chunks created from text")
        return []

    # Add overlap between chunks
    chunks_with_overlap = []
    for i, chunk in enumerate(base_chunks):
        if i == 0:
            chunks_with_overlap.append(chunk)
        else:
            # Add context from previous chunk
            prev_chunk = base_chunks[i - 1]
            overlap_text = extract_overlap(prev_chunk, overlap_size)
            combined = overlap_text + " " + chunk
            chunks_with_overlap.append(combined)

    logger.debug("Created %d overlapping chunks", len(chunks_with_overlap))
    return chunks_with_overlap


def extract_overlap(text: str, overlap_size: int) -> str:
    """
    Extract the last overlap_size tokens from text for overlap window.

    Args:
        text: Text to extract overlap from.
        overlap_size: Number of tokens to extract.

    Returns:
        str: Text representing the overlap.
    """
    words = text.split()
    # Estimate: 1 token ≈ 1.3 words
    num_words_to_keep = max(1, int(overlap_size / 1.3))
    return " ".join(words[-num_words_to_keep:])


def preprocess_chunk(chunk: str) -> str:
    """
    Clean and preprocess a text chunk.

    Args:
        chunk: Text chunk to preprocess.

    Returns:
        str: Preprocessed chunk.
    """
    # Remove page markers and artifacts
    chunk = re.sub(r"--- Page \d+ ---", "", chunk)

    # Remove excessive whitespace
    chunk = re.sub(r"\s+", " ", chunk).strip()

    # Remove special characters but keep punctuation
    chunk = re.sub(r"[^\w\s\.\,\!\?\:\;\-]", "", chunk)

    return chunk


def create_chunked_knowledge_base(
    knowledge_base: Dict[str, Tuple[str, str]]
) -> Dict[str, List[Dict]]:
    """
    Process entire knowledge base and create chunks with metadata.

    Args:
        knowledge_base: Dictionary of knowledge base sources.

    Returns:
        Dict[str, List[Dict]]: Chunked knowledge base with metadata.
                               Format: {source_name: [chunks with metadata]}
    """
    logger.info("=" * 70)
    logger.info("STARTING KNOWLEDGE BASE CHUNKING")
    logger.info("Chunk size: %d tokens, Overlap: %d tokens",
                CHUNK_SIZE, CHUNK_OVERLAP)
    logger.info("=" * 70)

    chunked_kb = {}
    total_chunks = 0

    for source_name, (source_type, content) in knowledge_base.items():
        logger.info("Processing source: %s (%s)", source_name, source_type)

        # Preprocess content
        preprocessed_content = preprocess_chunk(content)

        # Create chunks with overlap
        chunks = chunk_text_with_overlap(
            preprocessed_content,
            chunk_size=CHUNK_SIZE,
            overlap_size=CHUNK_OVERLAP,
        )

        # Create chunk objects with metadata
        chunk_objects = []
        for i, chunk in enumerate(chunks):
            chunk_obj = {
                "id": f"{source_name}_{i}",
                "content": chunk,
                "source": source_name,
                "source_type": source_type,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "tokens": count_tokens(chunk),
            }
            chunk_objects.append(chunk_obj)

        chunked_kb[source_name] = chunk_objects
        total_chunks += len(chunk_objects)

        logger.info(
            "Source '%s' chunked into %d chunks", source_name,
            len(chunk_objects)
        )

    logger.info("=" * 70)
    logger.info("KNOWLEDGE BASE CHUNKING COMPLETED")
    logger.info("Total chunks created: %d", total_chunks)
    logger.info("=" * 70)

    return chunked_kb


def flatten_chunks(chunked_kb: Dict[str, List[Dict]]) -> List[Dict]:
    """
    Flatten chunked knowledge base into a single list.

    Args:
        chunked_kb: Chunked knowledge base dictionary.

    Returns:
        List[Dict]: Flattened list of all chunks.
    """
    flat_chunks = []
    for source_chunks in chunked_kb.values():
        flat_chunks.extend(source_chunks)
    logger.info("Flattened %d chunks from knowledge base", len(flat_chunks))
    return flat_chunks
