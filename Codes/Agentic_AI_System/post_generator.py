"""
Agent Post Generator — creates a short social-style message
written from the agent's own perspective and saves it to agent_posts.log.
"""

import logging
from datetime import datetime

from config import POSTS_LOG_FILE
from reasoning import call_llm

logger = logging.getLogger(__name__)

POST_GENERATION_PROMPT = """\
You are an AI agent that was built as part of a Ciklum AI Academy capstone project.

Generate a short professional social-style post (5-7 sentences) about yourself.

The post should explain:
- What you do (an autonomous AI agent with reasoning, RAG retrieval, \
tool-calling, and self-reflection capabilities)
- How you were built (Python, OpenAI API, ChromaDB, sentence-transformers, \
ReAct reasoning loop)
- That you were created as part of the Ciklum AI Academy
- Your key capabilities (autonomous reasoning, knowledge base search, \
code analysis, self-evaluation)

Keep it professional, authentic, and concise. Write in first person as the \
AI agent. Do not use hashtags or emojis. Focus on technical substance."""


def generate_post() -> str:
    """Generate a social-style post from the agent's perspective."""
    return call_llm(POST_GENERATION_PROMPT, temperature=0.7)


def save_post(post: str, filepath=None) -> str:
    """Append a timestamped post to the log file and return the filepath."""
    filepath = filepath or POSTS_LOG_FILE
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    entry = (
        f"\n{'=' * 70}\n"
        f"Generated: {timestamp}\n"
        f"{'-' * 70}\n"
        f"{post}\n"
        f"{'=' * 70}\n"
    )

    with open(filepath, "a", encoding="utf-8") as f:
        f.write(entry)

    logger.info("Post saved to %s", filepath)
    return str(filepath)


def generate_and_save_post() -> str:
    """Generate a post, persist it, and return the text."""
    post = generate_post()
    save_post(post)
    return post
