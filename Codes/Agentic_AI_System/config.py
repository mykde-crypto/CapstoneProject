"""
Configuration for the Modern Agentic AI System.
Centralizes all settings: paths, models, agent parameters, and evaluation thresholds.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# Project Paths
# =============================================================================
PROJECT_ROOT = Path(__file__).parent
LOGS_DIR = PROJECT_ROOT / "logs"
LOGS_DIR.mkdir(exist_ok=True)

# Reference to existing RAG Chatbot's vector database (read-only)
RAG_CHATBOT_DIR = Path(r"Specify project RAG_Chatbot_Project folder here")
VECTOR_DB_DIR = RAG_CHATBOT_DIR / "embeddings" / "vector_db"
COLLECTION_NAME = "rag_knowledge_base"

# Knowledge base source paths (for file inspection tools)
PDF_INPUT_PATH = Path(r"specify pdf folder path here")
AUDIO_INPUT_PATH = Path(r"specify mp3 folder path here")

# =============================================================================
# Embedding Model (same as RAG Chatbot for vector DB compatibility)
# =============================================================================
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# =============================================================================
# LLM Configuration
# =============================================================================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0.7
LLM_MAX_TOKENS = 2000

# =============================================================================
# Agent Configuration
# =============================================================================
MAX_REASONING_STEPS = 10
MAX_REFLECTION_DEPTH = 3
CONFIDENCE_THRESHOLD = 0.7

# =============================================================================
# RAG Retrieval Configuration
# =============================================================================
TOP_K_RETRIEVAL = 5
SIMILARITY_THRESHOLD = 0.3

# =============================================================================
# Evaluation Thresholds
# =============================================================================
EVAL_RELEVANCE_THRESHOLD = 0.6
EVAL_CLARITY_THRESHOLD = 0.5
EVAL_ACCURACY_THRESHOLD = 0.7

# =============================================================================
# Tool Configuration
# =============================================================================
AVAILABLE_TOOLS = [
    "knowledge_search",
    "file_inspector",
    "code_analyzer",
    "list_directory",
    "summarize_text",
]

# =============================================================================
# Logging & Output
# =============================================================================
LOG_FILE = LOGS_DIR / "agent.log"
POSTS_LOG_FILE = PROJECT_ROOT / "agent_posts.log"

# =============================================================================
# Demo Tasks for Showcase
# =============================================================================
DEMO_TASKS = [
    (
        "What are the best practices for building production RAG systems? "
        "Search the knowledge base and provide a comprehensive analysis "
        "with specific recommendations."
    ),
    (
        "Analyze the RAG chatbot project structure and explain how data flows "
        "from PDF ingestion to answer generation. Inspect the relevant source files."
    ),
    (
        "Compare vector-only search vs hybrid search approaches for RAG systems. "
        "Use the knowledge base to find relevant information and provide "
        "a detailed comparison."
    ),
]
