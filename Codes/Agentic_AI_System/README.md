# Modern Agentic AI System

A self-reflective, tool-using AI agent built on top of a RAG (Retrieval-Augmented Generation) knowledge base. Developed as the **Ciklum AI Academy Capstone Project**.

---

## Overview

This project extends the existing **RAG Chatbot** by adding an autonomous agent layer that can:

| Capability | Description |
|---|---|
| **Plan** | Decompose a task into executable steps |
| **Reason** | Chain-of-thought analysis to decide the next action |
| **Act** | Call tools (RAG search, file inspection, code analysis, …) |
| **Reflect** | Self-evaluate each action and adjust strategy |
| **Evaluate** | Score its own output on relevance, accuracy, clarity, and depth |

The agent follows a **ReAct** (Reasoning + Acting) loop, producing a transparent trace of every thought, action, and reflection.

---

## Architecture

See [`architecture.mmd`](architecture.mmd) for the full Mermaid diagram. High-level flow:

```
Task  →  Plan  →  [ Reason → Act → Observe → Reflect ] × N  →  Synthesise  →  Evaluate
```

### Components

| File | Role |
|---|---|
| `config.py` | All configuration (paths, models, thresholds) |
| `rag_pipeline.py` | Connects to the existing ChromaDB vector store |
| `tools.py` | Tool registry & implementations (5 tools) |
| `reasoning.py` | Planning, chain-of-thought, self-reflection, synthesis |
| `evaluation.py` | LLM-as-judge scoring and execution metrics |
| `agent.py` | `AgenticAI` orchestrator — full ReAct loop |
| `post_generator.py` | Generates a social-style post from the agent's perspective |
| `main.py` | Entry point (demo mode + interactive mode) |

---

## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| LLM | OpenAI `gpt-4o-mini` via the `openai` SDK (≥ 1.0) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dim) |
| Vector DB | ChromaDB (persistent, cosine similarity) |
| Agent Pattern | ReAct (Reasoning + Acting) with self-reflection |
| Evaluation | LLM-as-Judge + quantitative execution metrics |

---

## Prerequisites

1. **Python 3.10+** installed.
2. **Existing RAG Chatbot vector database** already built (located at `../RAG_Chatbot_Project/embeddings/vector_db/`).
3. **OpenAI API key** set as an environment variable:
   ```
   set OPENAI_API_KEY=sk-...
   ```
   Or create a `.env` file in this directory:
   ```
   OPENAI_API_KEY=sk-...
   ```

---

## Installation

```bash
cd F:\DEMO\AI\CapstoneProject\Codes\Agentic_AI_System

# (Optional) create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

> **Note:** The project shares the virtual environment with the RAG Chatbot project. If you already installed its dependencies, most packages are available. Only `openai>=1.0` may need upgrading.

---

## How to Run

### Demo Mode (recommended for showcase)

Runs three predefined tasks that demonstrate planning, tool usage, reasoning, reflection, and evaluation:

```bash
python main.py
```

### Interactive Mode

Ask the agent anything — it will plan, reason, and act autonomously:

```bash
python main.py --interactive
```

Commands inside interactive mode:
- Type any task and press Enter.
- Type **`post`** to generate a social-style agent post.
- Type **`quit`** to exit.

---

## Tools Available to the Agent

| Tool | Description |
|---|---|
| `knowledge_search` | Semantic search over the RAG knowledge base (PDFs + audio transcripts) |
| `file_inspector` | Read and inspect file contents |
| `code_analyzer` | Analyse Python code structure (AST-based: classes, functions, imports) |
| `list_directory` | List files/folders in a directory |
| `summarize_text` | Heuristic key-point extraction from text |

---

## Evaluation Criteria

Each task is evaluated on five dimensions (0.0–1.0) using an LLM-as-judge approach:

- **Relevance** — Does the answer address the task?
- **Accuracy** — Is the information correct and sourced?
- **Clarity** — Is it well-structured and readable?
- **Reasoning Depth** — Did the agent show thoughtful analysis?
- **Completeness** — Are key aspects covered?

Execution metrics are also tracked: time, reasoning steps, tool calls, reflection confidence.

---

## Agent-Generated Post

After the demo, the agent generates a professional social-style post (5–7 sentences) written from its own perspective and appends it to **`agent_posts.log`**.

---

## Project Structure

```
Agentic_AI_System/
├── config.py              # Configuration (paths, models, thresholds)
├── rag_pipeline.py        # RAG integration (ChromaDB connector)
├── tools.py               # Tool registry and implementations
├── reasoning.py           # Planning, reasoning, reflection, synthesis
├── evaluation.py          # LLM-as-judge + execution metrics
├── agent.py               # AgenticAI orchestrator (ReAct loop)
├── post_generator.py      # Social post generation
├── main.py                # Entry point (demo + interactive)
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── architecture.mmd       # Mermaid architecture diagram
├── agent_posts.log        # Generated posts (created at runtime)
└── logs/
    └── agent.log          # Detailed execution log
```

---

## Optional Steps — Social Post Generation

1. Run `python main.py` — a post is generated automatically at the end of the demo.
2. Or in interactive mode, type `post`.
3. The post is appended to `agent_posts.log` with a timestamp.
4. Each post is 5–7 sentences explaining what the agent does, how it was built, and that it was created for the Ciklum AI Academy.

---

## Licence

Capstone project — Ciklum AI Academy.
