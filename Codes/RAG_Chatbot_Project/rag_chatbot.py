"""
RAG Chatbot Module for RAG Chatbot Project.

This module implements the complete RAG (Retrieval-Augmented Generation)
pipeline:
- Retrieves relevant context from vector database
- Generates answers using LLM with retrieved context
- Maintains conversation history

Functions:
    - init_chatbot: Initialize the RAG chatbot
    - ask_question: Process user question through RAG pipeline
    - build_prompt: Construct LLM prompt with context
    - parse_llm_response: Parse LLM output
"""

import logging
import os
from typing import Dict, List, Tuple, Optional
import openai
from retriever import (
    retrieve_context,
    format_context,
    assess_retrieval_quality,
    get_sources_from_context,
)
from config import (
    OPENAI_MODEL,
    OPENAI_TEMPERATURE,
    OPENAI_MAX_TOKENS,
    LLM_PROVIDER,
)

# Configure logging
logger = logging.getLogger(__name__)

# Set OpenAI API key from environment
openai.api_key = os.getenv("OPENAI_API_KEY")


def init_chatbot() -> Dict:
    """
    Initialize the RAG chatbot.

    Returns:
        Dict: Chatbot configuration and status.

    Raises:
        Exception: If initialization fails.
    """
    logger.info("=" * 70)
    logger.info("INITIALIZING RAG CHATBOT")
    logger.info("=" * 70)

    try:
        chatbot_info = {
            "status": "initialized",
            "llm_provider": LLM_PROVIDER,
            "model": OPENAI_MODEL,
            "temperature": OPENAI_TEMPERATURE,
            "max_tokens": OPENAI_MAX_TOKENS,
            "conversation_history": [],
        }

        logger.info("RAG Chatbot initialized successfully")
        logger.info("Configuration: %s", chatbot_info)
        return chatbot_info

    except Exception as e:
        logger.error("Failed to initialize chatbot: %s", str(e))
        raise


def build_prompt(
    query: str, context: str, system_prompt: Optional[str] = None
) -> str:
    """
    Build a complete prompt for the LLM with context.

    Args:
        query: User's question.
        context: Retrieved context from vector database.
        system_prompt: Optional custom system prompt.

    Returns:
        str: Complete prompt for LLM.
    """
    if system_prompt is None:
        system_prompt = (
            "You are an expert AI assistant specialized in Retrieval-Augmented "
            "Generation (RAG), vector databases, and enterprise AI systems. "
            "You provide accurate, well-researched answers based on the provided "
            "context. Always cite your sources and indicate which documents the "
            "information comes from."
        )

    prompt = f"""{system_prompt}

Use the following retrieved context to answer the user's question.
IMPORTANT: Extract and synthesize ALL relevant information from the context,
even if the context does not use the exact same terminology as the question.
Look for related concepts, examples, and details that address the question.
If the context contains partial information, provide what is available.
Only say you cannot answer if the context is truly unrelated to the question.

{context}

User Question: {query}

Provide a detailed, well-structured answer based on the retrieved context:"""

    logger.debug("Built prompt of length: %d characters", len(prompt))
    return prompt


def call_openai_api(prompt: str) -> str:
    """
    Call OpenAI API to generate response.

    Args:
        prompt: Complete prompt for LLM.

    Returns:
        str: Generated response from LLM.

    Raises:
        Exception: If API call fails.
    """
    logger.info("Calling OpenAI API with model: %s", OPENAI_MODEL)

    try:
        response = openai.ChatCompletion.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=OPENAI_TEMPERATURE,
            max_tokens=OPENAI_MAX_TOKENS,
        )

        answer = response.choices[0].message.content
        logger.info("Received response from OpenAI API")
        logger.debug("Response length: %d characters", len(answer))
        return answer

    except Exception as e:
        logger.error("OpenAI API call failed: %s", str(e))
        raise


def ask_question(query: str) -> Dict:
    """
    Process a user question through the complete RAG pipeline.

    Args:
        query: User's question.

    Returns:
        Dict: Complete response including answer, sources, and metadata.

    Raises:
        Exception: If processing fails.
    """
    logger.info("=" * 70)
    logger.info("PROCESSING QUERY: %s", query)
    logger.info("=" * 70)

    try:
        # Stage 1: Retrieve context
        logger.info("Stage 1: Retrieving context from vector database")
        retrieved_chunks = retrieve_context(query)

        # Stage 2: Assess retrieval quality
        logger.info("Stage 2: Assessing retrieval quality")
        quality_metrics = assess_retrieval_quality(retrieved_chunks)

        # Stage 3: Format context
        logger.info("Stage 3: Formatting context for LLM")
        formatted_context = format_context(retrieved_chunks)

        # Stage 4: Build prompt
        logger.info("Stage 4: Building LLM prompt")
        prompt = build_prompt(query, formatted_context)

        # Stage 5: Generate answer
        logger.info("Stage 5: Generating answer using LLM")
        answer = call_openai_api(prompt)

        # Stage 6: Extract sources
        logger.info("Stage 6: Extracting sources")
        sources = get_sources_from_context(retrieved_chunks)

        # Compile response
        response = {
            "query": query,
            "answer": answer,
            "sources": sources,
            "retrieved_chunks_count": len(retrieved_chunks),
            "retrieval_quality": quality_metrics,
            "chunks": retrieved_chunks,
        }

        logger.info("=" * 70)
        logger.info("QUERY PROCESSING COMPLETED")
        logger.info("Answer generated successfully")
        logger.info("=" * 70)

        return response

    except Exception as e:
        logger.error("Failed to process query: %s", str(e))
        raise


def format_response_for_logging(response: Dict) -> str:
    """
    Format chatbot response for logging.

    Args:
        response: Response dictionary from ask_question.

    Returns:
        str: Formatted response string.
    """
    formatted = []
    formatted.append("\n" + "=" * 70)
    formatted.append("CHATBOT RESPONSE")
    formatted.append("=" * 70)
    formatted.append(f"\nQuery: {response['query']}\n")
    formatted.append(f"Answer:\n{response['answer']}\n")
    formatted.append(
        f"\nSources: {', '.join(response['sources'])}\n"
    )
    formatted.append(
        f"Retrieved Chunks: {response['retrieved_chunks_count']}\n"
    )
    formatted.append(
        f"Retrieval Quality: {response['retrieval_quality']['quality_status']}\n"
    )
    formatted.append(f"Relevance Score: "
                     f"{response['retrieval_quality']['avg_relevance_score']:.4f}\n")
    formatted.append("=" * 70 + "\n")

    return "".join(formatted)
