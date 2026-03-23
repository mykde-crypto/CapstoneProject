"""
Tool definitions and registry for the Agentic AI System.
Each tool is a callable with metadata (description, parameters).
Tools are executed through the registry, providing a uniform interface for the agent.
"""

import ast
import logging
from pathlib import Path
from typing import Dict, Any, Callable

from rag_pipeline import (
    search_knowledge_base,
    format_context,
    assess_retrieval_quality,
)
from config import (
    RAG_CHATBOT_DIR,
    PROJECT_ROOT,
    PDF_INPUT_PATH,
    AUDIO_INPUT_PATH,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tool Registry
# ---------------------------------------------------------------------------
TOOL_REGISTRY: Dict[str, Dict[str, Any]] = {}

# Directories the agent is allowed to access via file-based tools
_ALLOWED_ROOTS = [PROJECT_ROOT, RAG_CHATBOT_DIR, PDF_INPUT_PATH, AUDIO_INPUT_PATH]


def register_tool(name: str, description: str, parameters: Dict):
    """Decorator to register a tool in the global registry."""

    def decorator(func: Callable):
        TOOL_REGISTRY[name] = {
            "function": func,
            "description": description,
            "parameters": parameters,
        }
        return func

    return decorator


def _is_path_allowed(path: Path) -> bool:
    """Check that a resolved path falls under one of the allowed roots."""
    resolved = path.resolve()
    return any(
        str(resolved).startswith(str(root.resolve())) for root in _ALLOWED_ROOTS
    )


# ---------------------------------------------------------------------------
# Tool: knowledge_search
# ---------------------------------------------------------------------------
@register_tool(
    name="knowledge_search",
    description=(
        "Search the RAG knowledge base for information about RAG systems, "
        "retrieval techniques, and AI topics. Returns relevant chunks from "
        "PDFs and transcribed audio."
    ),
    parameters={
        "query": "The search query string",
        "top_k": "Number of results to return (default: 5)",
    },
)
def knowledge_search(query: str, top_k: int = 5) -> Dict[str, Any]:
    """Search the knowledge base and return formatted results."""
    chunks = search_knowledge_base(query, top_k=top_k)
    quality = assess_retrieval_quality(chunks)
    context = format_context(chunks)
    return {
        "context": context,
        "chunks_found": len(chunks),
        "quality": quality,
        "sources": list(
            {c["metadata"].get("source", "unknown") for c in chunks}
        ),
    }


# ---------------------------------------------------------------------------
# Tool: file_inspector
# ---------------------------------------------------------------------------
@register_tool(
    name="file_inspector",
    description=(
        "Read and inspect the contents of a file. Useful for analysing code, "
        "configuration, or documentation files in the project."
    ),
    parameters={
        "file_path": "Absolute path to the file to inspect",
        "max_lines": "Maximum lines to return (default: 100)",
    },
)
def file_inspector(file_path: str, max_lines: int = 100) -> Dict[str, Any]:
    """Return the (possibly truncated) contents of a file."""
    path = Path(file_path)

    if not _is_path_allowed(path):
        return {"error": "Access denied: path outside allowed directories"}
    if not path.exists():
        return {"error": f"File not found: {file_path}"}
    if not path.is_file():
        return {"error": f"Not a file: {file_path}"}

    try:
        content = path.read_text(encoding="utf-8", errors="replace")
        lines = content.split("\n")
        return {
            "file_path": str(path),
            "content": "\n".join(lines[:max_lines]),
            "total_lines": len(lines),
            "truncated": len(lines) > max_lines,
            "file_size_bytes": path.stat().st_size,
        }
    except Exception as e:
        return {"error": f"Failed to read file: {e}"}


# ---------------------------------------------------------------------------
# Tool: code_analyzer
# ---------------------------------------------------------------------------
@register_tool(
    name="code_analyzer",
    description=(
        "Analyse a Python file for its structure: classes, functions, "
        "imports, and basic metrics."
    ),
    parameters={"file_path": "Absolute path to the Python file to analyse"},
)
def code_analyzer(file_path: str) -> Dict[str, Any]:
    """Parse a Python file's AST and return structural information."""
    path = Path(file_path)

    if not _is_path_allowed(path):
        return {"error": "Access denied: path outside allowed directories"}
    if not path.exists() or path.suffix != ".py":
        return {"error": f"Invalid Python file: {file_path}"}

    try:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)

        classes = []
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.ClassDef):
                methods = [
                    n.name
                    for n in node.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                classes.append(
                    {"name": node.name, "methods": methods, "line": node.lineno}
                )

        top_level_functions = []
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.FunctionDef):
                top_level_functions.append(
                    {
                        "name": node.name,
                        "line": node.lineno,
                        "args": len(node.args.args),
                    }
                )

        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                imports.append(
                    f"from {node.module}" if node.module else "relative import"
                )

        return {
            "file_path": str(path),
            "total_lines": len(source.split("\n")),
            "classes": classes,
            "top_level_functions": top_level_functions,
            "imports": imports,
            "has_docstrings": bool(ast.get_docstring(tree)),
        }
    except SyntaxError as e:
        return {"error": f"Syntax error in {file_path}: {e}"}
    except Exception as e:
        return {"error": f"Analysis failed: {e}"}


# ---------------------------------------------------------------------------
# Tool: list_directory
# ---------------------------------------------------------------------------
@register_tool(
    name="list_directory",
    description=(
        "List files and directories in a given path. Useful for exploring "
        "project structure."
    ),
    parameters={
        "dir_path": "Absolute path to the directory to list",
        "recursive": "If true, list recursively (default: false)",
    },
)
def list_directory(
    dir_path: str, recursive: bool = False
) -> Dict[str, Any]:
    """Return the contents of a directory."""
    path = Path(dir_path)

    if not _is_path_allowed(path):
        return {"error": "Access denied: path outside allowed directories"}
    if not path.exists() or not path.is_dir():
        return {"error": f"Invalid directory: {dir_path}"}

    try:
        entries = []
        iterator = sorted(path.rglob("*")) if recursive else sorted(path.iterdir())
        for item in iterator:
            rel = item.relative_to(path)
            entries.append(
                {
                    "path": str(rel),
                    "type": "directory" if item.is_dir() else "file",
                    "size": item.stat().st_size if item.is_file() else None,
                }
            )
        return {
            "directory": str(path),
            "entries": entries[:200],
            "total_count": len(entries),
        }
    except Exception as e:
        return {"error": f"Failed to list directory: {e}"}


# ---------------------------------------------------------------------------
# Tool: summarize_text
# ---------------------------------------------------------------------------
@register_tool(
    name="summarize_text",
    description=(
        "Create a structured summary of the provided text, extracting "
        "key points and concepts using heuristic extraction."
    ),
    parameters={
        "text": "The text to summarise",
        "max_points": "Maximum number of key points (default: 5)",
    },
)
def summarize_text(text: str, max_points: int = 5) -> Dict[str, Any]:
    """Extract key sentences as a summary (heuristic, no LLM call)."""
    sentences = [
        s.strip() for s in text.replace("\n", " ").split(".") if len(s.strip()) > 20
    ]

    key_points = []
    if sentences:
        key_points.append(sentences[0])
        remaining = sorted(sentences[1:], key=len, reverse=True)
        for sent in remaining[: max_points - 1]:
            key_points.append(sent)

    word_count = len(text.split())
    return {
        "key_points": [kp.rstrip(".") + "." for kp in key_points[:max_points]],
        "original_word_count": word_count,
        "sentence_count": len(sentences),
        "summary_coverage": f"{min(len(key_points), max_points)}/{len(sentences)} sentences",
    }


# ---------------------------------------------------------------------------
# Registry helpers
# ---------------------------------------------------------------------------
def execute_tool(name: str, **kwargs) -> Dict[str, Any]:
    """Execute a registered tool by name with the given keyword arguments."""
    tool = TOOL_REGISTRY.get(name)
    if not tool:
        return {"error": f"Unknown tool: {name}"}

    try:
        logger.info("Executing tool: %s with args: %s", name, list(kwargs.keys()))
        result = tool["function"](**kwargs)
        logger.info("Tool '%s' executed successfully", name)
        return result
    except Exception as e:
        logger.error("Tool '%s' failed: %s", name, e)
        return {"error": f"Tool execution failed: {e}"}


def get_tools_description() -> str:
    """Return a formatted description of every registered tool."""
    lines = []
    for name, info in TOOL_REGISTRY.items():
        params = ", ".join(f"{k}: {v}" for k, v in info["parameters"].items())
        lines.append(f"- {name}({params}): {info['description']}")
    return "\n".join(lines)
