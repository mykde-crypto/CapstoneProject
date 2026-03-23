"""
Main Execution Script for RAG Chatbot Project.

This module orchestrates the complete RAG pipeline:
1. Load knowledge base (PDFs + audio)
2. Process and chunk text
3. Generate embeddings
4. Populate vector database
5. Test with predefined queries
6. Log all responses

Usage:
    python main.py
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
import openai
from data_loader import load_knowledge_base
from text_processor import create_chunked_knowledge_base, flatten_chunks
from embedding_manager import add_embeddings_to_db, init_vector_db
from rag_chatbot import init_chatbot, ask_question, format_response_for_logging
from config import (
    CHATBOT_LOG_FILE,
    ERROR_LOG_FILE,
    LOG_LEVEL,
    LOG_FORMAT,
    TEST_QUERIES,
)

# ============================================================================
# LOGGING SETUP
# ============================================================================


def setup_logging() -> None:
    """Setup logging configuration for the application."""
    # Create logs directory if it doesn't exist
    log_dir = CHATBOT_LOG_FILE.parent
    log_dir.mkdir(parents=True, exist_ok=True)

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL),
        format=LOG_FORMAT,
        handlers=[
            logging.FileHandler(CHATBOT_LOG_FILE),
            logging.FileHandler(ERROR_LOG_FILE),
            logging.StreamHandler(sys.stdout),
        ],
    )

    logger = logging.getLogger(__name__)
    logger.info("Logging setup completed")
    logger.info("Log file: %s", CHATBOT_LOG_FILE)


# ============================================================================
# MAIN PIPELINE
# ============================================================================


def main() -> None:
    """
    Execute the complete RAG pipeline.

    This function:
    1. Sets up logging
    2. Loads knowledge base from PDFs and audio
    3. Processes and chunks the content
    4. Generates embeddings and stores in vector DB
    5. Tests the RAG chatbot with predefined queries
    6. Logs all responses
    """
    logger = logging.getLogger(__name__)

    logger.info("=" * 70)
    logger.info("RAG CHATBOT PIPELINE - STARTING")
    logger.info("Timestamp: %s", datetime.now().isoformat())
    logger.info("=" * 70)

    try:
        # ====================================================================
        # STEP 1: LOAD KNOWLEDGE BASE
        # ====================================================================
        logger.info("\n%s", "STEP 1: LOADING KNOWLEDGE BASE".center(70, "="))
        knowledge_base = load_knowledge_base()
        logger.info(
            "Knowledge base loaded with %d sources", len(knowledge_base)
        )

        # ====================================================================
        # STEP 2: CHUNK TEXT
        # ====================================================================
        logger.info("\n%s", "STEP 2: CHUNKING TEXT".center(70, "="))
        chunked_kb = create_chunked_knowledge_base(knowledge_base)
        flat_chunks = flatten_chunks(chunked_kb)
        logger.info("Knowledge base chunked into %d chunks", len(flat_chunks))

        # ====================================================================
        # STEP 3: INITIALIZE VECTOR DATABASE
        # ====================================================================
        logger.info(
            "\n%s", "STEP 3: INITIALIZING VECTOR DATABASE".center(70, "=")
        )
        init_vector_db()

        # ====================================================================
        # STEP 4: ADD EMBEDDINGS TO DATABASE
        # ====================================================================
        logger.info(
            "\n%s",
            "STEP 4: GENERATING EMBEDDINGS".center(70, "="),
        )
        total_added = add_embeddings_to_db(flat_chunks)
        logger.info(
            "Successfully added %d embeddings to vector database",
            total_added,
        )

        # ====================================================================
        # STEP 5: INITIALIZE CHATBOT
        # ====================================================================
        logger.info("\n%s", "STEP 5: INITIALIZING CHATBOT".center(70, "="))
        chatbot = init_chatbot()

        # ====================================================================
        # STEP 6: TEST CHATBOT WITH PREDEFINED QUERIES
        # ====================================================================
        logger.info(
            "\n%s", "STEP 6: TESTING CHATBOT".center(70, "=")
        )

        test_results = []
        for i, query in enumerate(TEST_QUERIES, 1):
            logger.info("\n--- Test Query %d of %d ---", i, len(TEST_QUERIES))
            logger.info("Query: %s", query)

            try:
                response = ask_question(query)
                test_results.append(response)

                # Format and log response
                formatted_response = format_response_for_logging(response)
                logger.info(formatted_response)

            except Exception as e:
                logger.error("Error processing test query %d: %s", i, str(e))
                logger.exception("Full exception trace:")

        # ====================================================================
        # STEP 7: GENERATE SUMMARY
        # ====================================================================
        logger.info("\n%s", "STEP 7: GENERATING SUMMARY".center(70, "="))
        logger.info("Pipeline completed successfully!")
        logger.info("Processed queries: %d", len(test_results))
        logger.info("Timestamp: %s", datetime.now().isoformat())

        # Print summary to console
        print("\n" + "=" * 70)
        print("RAG CHATBOT PIPELINE - SUMMARY".center(70))
        print("=" * 70)
        print(f"✓ Knowledge base sources loaded: {len(knowledge_base)}")
        print(f"✓ Text chunks created: {len(flat_chunks)}")
        print(f"✓ Embeddings generated: {total_added}")
        print(f"✓ Test queries processed: {len(test_results)}")
        print(f"✓ Log file: {CHATBOT_LOG_FILE}")
        print("=" * 70 + "\n")

        logger.info("=" * 70)
        logger.info("RAG CHATBOT PIPELINE - COMPLETED")
        logger.info("=" * 70)

    except Exception as e:
        logger.error("Pipeline execution failed: %s", str(e))
        logger.exception("Full exception trace:")
        print("\n" + "=" * 70)
        print("ERROR: Pipeline execution failed")
        print("=" * 70)
        print(f"Error details: {str(e)}")
        print(f"Check logs at: {CHATBOT_LOG_FILE}")
        print("=" * 70 + "\n")
        raise


# ============================================================================
# ENTRY POINT
# ============================================================================


if __name__ == "__main__":
    # Setup logging first
    setup_logging()
    logger = logging.getLogger(__name__)

    try:
        # Run the main pipeline
        main()
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error("Unexpected error in main execution: %s", str(e))
        logger.exception("Full exception trace:")
        sys.exit(1)
