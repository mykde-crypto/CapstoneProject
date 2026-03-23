"""
Configuration file for RAG Chatbot Project.

This module contains all configuration settings for the RAG pipeline
including paths, model parameters, and processing settings.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ============================================================================
# PROJECT PATHS
# ============================================================================

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
AUDIO_DIR = DATA_DIR / "audio"
EMBEDDINGS_DIR = PROJECT_ROOT / "embeddings"
VECTOR_DB_DIR = EMBEDDINGS_DIR / "vector_db"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories if they don't exist
for directory in [PDF_DIR, AUDIO_DIR, VECTOR_DB_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ============================================================================
# FILE PATHS
# ============================================================================

# Configurable paths for PDF and Audio directories
# Override via .env file or environment variables
PDF_INPUT_PATH = os.getenv(
    "PDF_INPUT_PATH",
    r"specify pdf source folder here"
)
AUDIO_INPUT_PATH = os.getenv(
    "AUDIO_INPUT_PATH",
    r"specify mp3 source folder here"
)

# Function to get list of files from a directory
def get_files_from_directory(directory_path, file_extension):
    """
    Get list of files with specific extension from a directory.
    
    Args:
        directory_path (str): Path to the directory
        file_extension (str): File extension to filter (e.g., '.pdf', '.mp3')
    
    Returns:
        list: List of filenames with the specified extension
    """
    try:
        if not os.path.exists(directory_path):
            print(f"Warning: Directory does not exist: {directory_path}")
            return []
        
        files = [f for f in os.listdir(directory_path) 
                if f.lower().endswith(file_extension.lower())]
        return sorted(files)
    except Exception as e:
        print(f"Error reading directory {directory_path}: {e}")
        return []

# Dynamically get PDF and Audio files from configured directories
PDF_FILES = get_files_from_directory(PDF_INPUT_PATH, '.pdf')
AUDIO_FILES = get_files_from_directory(AUDIO_INPUT_PATH, '.mp3')

# Log file paths
CHATBOT_LOG_FILE = LOGS_DIR / "chatbot_responses.log"
ERROR_LOG_FILE = LOGS_DIR / "errors.log"

# ============================================================================
# TEXT PROCESSING PARAMETERS
# ============================================================================

# Chunk size in tokens (approximate)
CHUNK_SIZE = 500

# Overlap between chunks in tokens
CHUNK_OVERLAP = 100

# Separator patterns for chunking (tried in order)
CHUNK_SEPARATORS = ["\n\n", "\n", ". ", " "]

# ============================================================================
# EMBEDDING PARAMETERS
# ============================================================================

# Embedding model name from Hugging Face
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Alternative models (better quality but slower):
# "sentence-transformers/all-mpnet-base-v2"
# "sentence-transformers/paraphrase-MiniLM-L6-v2"

# ============================================================================
# VECTOR DATABASE PARAMETERS
# ============================================================================

# Vector database type: "chroma" or "qdrant"
VECTOR_DB_TYPE = "chroma"

# Chroma settings
CHROMA_COLLECTION_NAME = "rag_knowledge_base"
CHROMA_PERSIST_DIRECTORY = str(VECTOR_DB_DIR)

# Number of results to retrieve during search
TOP_K_RETRIEVAL = 3

# Similarity threshold for retrieval
SIMILARITY_THRESHOLD = 0.3

# ============================================================================
# LLM PARAMETERS
# ============================================================================

# LLM provider: "openai" or "local"
LLM_PROVIDER = "openai"

# OpenAI settings
OPENAI_MODEL = "gpt-4o-mini"
OPENAI_TEMPERATURE = 0.7
OPENAI_MAX_TOKENS = 2000

# Local LLM settings (if using Ollama or similar)
LOCAL_LLM_URL = "http://localhost:11434/api/generate"
LOCAL_LLM_MODEL = "mistral"

# ============================================================================
# SPEECH-TO-TEXT PARAMETERS
# ============================================================================

# Whisper model size: tiny, base, small, medium, large
WHISPER_MODEL_SIZE = "base"

# Language for transcription (None for auto-detection)
WHISPER_LANGUAGE = "en"

# ============================================================================
# LOGGING PARAMETERS
# ============================================================================

# Logging level: DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_LEVEL = "INFO"

# Log format
LOG_FORMAT = (
    "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

# ============================================================================
# TEST QUERIES
# ============================================================================

TEST_QUERIES = [
    "What are the production 'Do's' for RAG?",
    "What is the difference between standard retrieval and the ColPali "
    "approach?",
    "Why is hybrid search better than vector-only search?",
]
