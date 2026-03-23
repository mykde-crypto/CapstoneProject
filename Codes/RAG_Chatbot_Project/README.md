# RAG Chatbot Project - Complete Documentation

## 📋 Project Overview

This project implements a complete **Retrieval-Augmented Generation (RAG)** pipeline that builds an intelligent chatbot capable of ingesting and processing a multi-format knowledge base consisting of:
- **PDF Documents**: Text-based knowledge sources
- **Audio Recordings (MP3)**: Transcribed to text using speech-to-text technology

The chatbot can answer questions by retrieving relevant context from the knowledge base and generating informed responses using an LLM (Large Language Model).

## 🎯 Key Features

✅ **Multi-Format Data Ingestion**
   - PDF text extraction using `pdfplumber`
   - Audio transcription using OpenAI Whisper

✅ **Intelligent Text Chunking**
   - Semantic chunking for meaningful context preservation
   - Overlapping windows for better context retention
   - Token-based chunk sizing

✅ **Vector Embeddings**
   - High-quality embeddings using `sentence-transformers`
   - ChromaDB for efficient vector storage and retrieval

✅ **Retrieval-Augmented Generation**
   - Semantic search to find relevant context
   - LLM integration with context-aware prompting
   - Source tracking and citation

✅ **PEP 8 Compliant Code**
   - Professional code formatting
   - Clear documentation and logging
   - Error handling and validation

## 📁 Project Structure

```
RAG_Chatbot_Project/
├── PROJECT_PLAN.md                  # Detailed implementation plan
├── README.md                        # This file
├── requirements.txt                 # Python dependencies
├── config.py                        # Configuration settings
├── data_loader.py                   # Load PDFs and audio files
├── text_processor.py                # Chunk and preprocess text
├── embedding_manager.py             # Handle embeddings & vector DB
├── retriever.py                     # Retrieve relevant context
├── rag_chatbot.py                   # RAG pipeline & LLM integration
├── main.py                          # Main execution script
├── data/                            # Data storage
│   ├── pdfs/                        # PDF files (will be linked)
│   └── audio/                       # Audio files (MP3)
├── embeddings/                      # Vector database storage
│   └── vector_db/                   # ChromaDB persistence
└── logs/                            # Output logs
    ├── chatbot_responses.log        # Main chatbot responses
    └── errors.log                   # Error tracking
```

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.8+
- pip package manager
- OpenAI API key (for GPT-4 integration)
- ~4GB disk space for models and databases

### 2. Installation

#### Step 1: Create a Python Virtual Environment
```powershell
# Navigate to project directory
cd F:\DEMO\AI\CapstoneProject\Codes\RAG_Chatbot_Project

# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1
```

#### Step 2: Install Dependencies
```powershell
pip install -r requirements.txt
```

#### Step 3: Set Up Environment Variables
Create a `.env` file in the project root:
```
OPENAI_API_KEY=your_api_key_here
OPENAI_ORG_ID=your_org_id  # Optional
```

#### Step 4: Verify Knowledge Base Files
Ensure files exist at:
- PDF files: `f:\DEMO\AI\Homework4\Knowladge Base\pdf\`
- Audio files: `f:\DEMO\AI\Homework4\Knowladge Base\mp3\`

Required files:
- `Part1_Productized_and_Enterprise_RAG.pdf`
- `Part1_RAG_Intro.pdf`
- `Part2_Architecture_and_Design_Patterns.pdf`
- `Part2_Databases_for_GenAI.pdf`
- Corresponding `.mp3` files

### 3. Running the Pipeline

```powershell
# Activate virtual environment if not already active
.\venv\Scripts\Activate.ps1

# Run the main pipeline
python main.py
```

This will:
1. Load all PDF and audio files
2. Extract and process text
3. Generate embeddings
4. Populate the vector database
5. Test the chatbot with predefined queries
6. Log all responses

## 📊 Pipeline Stages

### Stage 1: Data Loading
- Extracts text from PDF files using `pdfplumber`
- Transcribes MP3 audio using OpenAI Whisper
- Combines all text into a unified knowledge base

**Duration**: ~5-10 minutes (depending on file sizes and audio length)

### Stage 2: Text Processing
- Splits text into semantic chunks
- Creates overlapping windows for context preservation
- Maintains metadata (source, chunk number, etc.)

**Output**: ~500-1000 text chunks

### Stage 3: Embedding Generation
- Converts text chunks to vector embeddings
- Uses `sentence-transformers` (all-MiniLM-L6-v2)
- Stores embeddings in ChromaDB

**Duration**: ~2-5 minutes

### Stage 4: Retrieval
- Converts user query to embedding
- Performs semantic similarity search
- Retrieves top-K most relevant chunks (K=5)

**Speed**: <100ms per query

### Stage 5: Generation
- Formats retrieved context with source attribution
- Constructs LLM prompt with context and query
- Calls OpenAI GPT-4 API
- Returns generated answer with sources

**Duration**: ~2-5 seconds per query

## 🧪 Testing

### Test Queries

The pipeline tests the chatbot with three predefined queries:

**Query 1: Production Best Practices**
```
"What are the production 'Do's' for RAG?"
```
Expected: Retrieves production guidelines from RAG documentation

**Query 2: Advanced Retrieval Methods**
```
"What is the difference between standard retrieval and the ColPali approach?"
```
Expected: Compares different retrieval strategies

**Query 3: Search Strategy Comparison**
```
"Why is hybrid search better than vector-only search?"
```
Expected: Explains advantages of hybrid search approaches

### Running Tests Manually

```python
# In Python REPL or script
from rag_chatbot import ask_question

response = ask_question("What are the production 'Do's' for RAG?")
print(response["answer"])
print(f"Sources: {response['sources']}")
```

## 📝 Logging & Output

### Log Files

**Main Log**: `logs/chatbot_responses.log`
- Complete execution trace
- Query processing details
- Retrieved context and sources
- LLM responses

**Error Log**: `logs/errors.log`
- Error tracking
- Exception details
- Stack traces

### Log Format
```
2026-03-21 14:30:45,123 - module_name - INFO - Message text
```

### Viewing Logs

```powershell
# View main log (last 100 lines)
Get-Content logs\chatbot_responses.log -Tail 100

# Search for specific query
Select-String "production" logs\chatbot_responses.log

# View errors
Get-Content logs\errors.log
```

## ⚙️ Configuration

### Key Configuration Options

Edit `config.py` to customize:

```python
# Chunk settings
CHUNK_SIZE = 500              # tokens per chunk
CHUNK_OVERLAP = 100           # overlapping tokens

# Embedding model
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Vector DB
TOP_K_RETRIEVAL = 5           # number of chunks to retrieve
SIMILARITY_THRESHOLD = 0.3    # minimum relevance threshold

# LLM settings
OPENAI_MODEL = "gpt-4"
OPENAI_TEMPERATURE = 0.7      # creativity level (0-1)
OPENAI_MAX_TOKENS = 1000      # max response length

# Whisper settings
WHISPER_MODEL_SIZE = "base"   # model size (tiny, base, small, etc.)
```

## 🔧 Troubleshooting

### Common Issues

**1. "API key not found"**
```
Solution: Add OPENAI_API_KEY to .env file
```

**2. "PDF file not found"**
```
Solution: Verify PDF paths in config.py match actual file locations
```

**3. "CUDA out of memory"**
```
Solution: Change EMBEDDING_MODEL to smaller model:
- From: all-mpnet-base-v2
- To: all-MiniLM-L6-v2
```

**4. "Whisper model download fails"**
```
Solution: Download manually:
import whisper
whisper.load_model("base")
```

**5. "ChromaDB connection error"**
```
Solution: Delete embeddings/vector_db and run pipeline again
```

## 📊 Performance Metrics

### Typical Performance

| Metric | Value |
|--------|-------|
| Knowledge base load time | 5-10 minutes |
| Text chunking time | 1-2 minutes |
| Embedding generation | 2-5 minutes |
| Vector DB population | <1 minute |
| Query retrieval time | 50-150ms |
| LLM response generation | 2-5 seconds |
| **Total first run** | **15-25 minutes** |
| **Subsequent queries** | **3-6 seconds** |

### Quality Metrics

- **Embedding dimension**: 384 (MiniLM)
- **Vector DB size**: ~50-100 MB (varies by chunks)
- **Average retrieval relevance**: 0.65-0.75
- **LLM context tokens**: ~500-1500 per query

## 🛠️ Code Quality

### PEP 8 Compliance

All code follows [PEP 8 - Style Guide for Python Code](https://peps.python.org/pep-0008/):

✅ Line length: ≤79 characters
✅ Indentation: 4 spaces
✅ Imports: Organized and grouped
✅ Naming: snake_case for functions/variables
✅ Documentation: Comprehensive docstrings
✅ Comments: Clear and meaningful

### Code Quality Tools

```powershell
# Check code style
flake8 *.py

# Format code automatically
black *.py

# Auto-fix PEP 8 issues
autopep8 --in-place *.py

# Run tests
pytest
```

## 📚 Technology Stack

| Component | Library | Version |
|-----------|---------|---------|
| PDF Processing | pdfplumber | 0.10.3 |
| Audio Processing | librosa | 0.10.0 |
| Speech-to-Text | OpenAI Whisper | 20231106 |
| Embeddings | sentence-transformers | 2.2.2 |
| Vector DB | ChromaDB | 0.4.10 |
| LLM | OpenAI GPT-4 | - |
| Tokenization | tiktoken | 0.5.1 |

## 🎓 Learning Resources

### Understanding RAG

1. **RAG Basics**: See `Part1_RAG_Intro.pdf`
2. **Architecture Patterns**: See `Part2_Architecture_and_Design_Patterns.pdf`
3. **Production Deployment**: See `Part1_Productized_and_Enterprise_RAG.pdf`
4. **Vector Databases**: See `Part2_Databases_for_GenAI.pdf`

### Key Concepts

- **Retrieval**: Finding relevant context from knowledge base
- **Augmentation**: Adding context to LLM prompts
- **Generation**: LLM producing answers with context
- **Embeddings**: Dense vector representations of text
- **Vector Database**: Efficient similarity search

## 📈 Future Enhancements

Possible improvements for production deployment:

1. **Hybrid Search**: Combine vector and keyword search
2. **Re-ranking**: Use cross-encoders for better relevance
3. **Caching**: Store common queries and responses
4. **Fine-tuning**: Fine-tune embeddings on domain data
5. **Multi-LLM**: Support multiple LLM providers
6. **Web Interface**: Add Flask/FastAPI web UI
7. **Streaming**: Stream LLM responses for real-time interaction
8. **Metrics**: Track retrieval accuracy and LLM quality
9. **Feedback Loop**: Improve from user feedback
10. **Async Processing**: Handle concurrent requests

## 📄 License

This project is created for educational purposes.

## ✍️ Author

Created as part of AI Capstone Project
Date: March 2026

## 📞 Support

For issues or questions:
1. Check the troubleshooting section above
2. Review log files in `logs/` directory
3. Consult the documentation in each module
4. Check original knowledge base PDFs for context

---

**Last Updated**: March 21, 2026
**Status**: Ready for Production Testing ✅
