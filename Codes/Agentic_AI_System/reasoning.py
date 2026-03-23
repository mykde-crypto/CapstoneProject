"""
Reasoning and Self-Reflection Engine for the Agentic AI System.

Implements:
- Planning: decompose a task into actionable steps.
- Chain-of-thought reasoning: decide the next action at each step.
- Self-reflection: evaluate the effectiveness of each action.
- Synthesis: combine all observations into a coherent final answer.
"""

import json
import logging
from typing import Dict, Any, List

from openai import OpenAI

from config import (
    OPENAI_API_KEY,
    LLM_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
)

logger = logging.getLogger(__name__)

_client = None


def _get_client() -> OpenAI:
    """Lazy-initialise the OpenAI client."""
    global _client
    if _client is None:
        _client = OpenAI(api_key=OPENAI_API_KEY)
    return _client


# =========================================================================
# Prompt Templates
# =========================================================================

PLANNING_PROMPT = """\
You are an AI agent planner. Given a task, create a step-by-step plan.

Available tools:
{tools_description}

Task: {task}

Create a concise plan with numbered steps. Each step should specify:
1. What to do
2. Which tool to use (if any)
3. What information is needed

Output your plan as a JSON array of steps:
[
    {{"step": 1, "action": "description", "tool": "tool_name or null", \
"tool_args": {{}} or null, "reasoning": "why this step"}}
]

Keep the plan focused and practical (3-7 steps max)."""


REASONING_PROMPT = """\
You are an AI reasoning agent. Based on the current context, decide the next action.

Task: {task}
Plan: {plan}
Current step: {current_step}
Previous observations: {observations}

Available tools:
{tools_description}

Decide what to do next. Respond with a JSON object:
{{
    "thought": "your reasoning about what to do",
    "action": "tool_name" or "final_answer",
    "action_input": {{"key": "value"}} or {{"answer": "your final answer"}},
    "confidence": 0.0
}}"""


REFLECTION_PROMPT = """\
You are a self-reflective AI agent. Evaluate your recent action and its result.

Task: {task}
Action taken: {action}
Action input: {action_input}
Result: {result}
Step in plan: {current_step}

Reflect on:
1. Was this action effective? Did it provide useful information?
2. Is the result relevant to the task?
3. What should be done differently?
4. Should the plan be adjusted?
5. Confidence level (0.0-1.0) in progress toward the goal.

Respond with a JSON object:
{{
    "effectiveness": "high/medium/low",
    "relevance": "high/medium/low",
    "insight": "key takeaway from this action",
    "adjustment": "suggested plan adjustment or null",
    "confidence": 0.0,
    "should_continue": true
}}"""


SYNTHESIS_PROMPT = """\
You are an AI agent synthesising findings into a final answer.

Task: {task}

All observations and reflections:
{observations}

Synthesise a comprehensive, well-structured answer that:
1. Directly addresses the task
2. References specific sources/evidence from observations
3. Provides actionable insights
4. Acknowledges any limitations or uncertainties

Provide your final answer:"""


# =========================================================================
# LLM Interaction
# =========================================================================

def call_llm(
    prompt: str,
    temperature: float = None,
    max_tokens: int = None,
) -> str:
    """Send a single-turn prompt to the LLM and return the text response."""
    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature if temperature is not None else LLM_TEMPERATURE,
            max_tokens=max_tokens or LLM_MAX_TOKENS,
        )
        return response.choices[0].message.content
    except Exception as e:
        logger.error("LLM call failed: %s", e)
        raise


def _parse_json_from_text(text: str):
    """Extract the first JSON object or array from *text*."""
    # Try object first, then array
    for open_ch, close_ch in [("{", "}"), ("[", "]")]:
        start = text.find(open_ch)
        end = text.rfind(close_ch)
        if start >= 0 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


# =========================================================================
# Planning
# =========================================================================

def create_plan(task: str, tools_description: str) -> List[Dict]:
    """Create an execution plan for the given task."""
    prompt = PLANNING_PROMPT.format(
        task=task, tools_description=tools_description
    )
    response = call_llm(prompt, temperature=0.3)
    parsed = _parse_json_from_text(response)

    if isinstance(parsed, list) and parsed:
        logger.info("Created plan with %d steps", len(parsed))
        return parsed

    logger.warning("Failed to parse plan — using single-step fallback")
    return [
        {
            "step": 1,
            "action": "Search for relevant information",
            "tool": "knowledge_search",
            "tool_args": {"query": task},
            "reasoning": "Start by searching the knowledge base",
        }
    ]


# =========================================================================
# Reasoning (next action)
# =========================================================================

def reason_next_action(
    task: str,
    plan: List[Dict],
    current_step: int,
    observations: List[str],
    tools_description: str,
) -> Dict:
    """Determine the next action using chain-of-thought reasoning."""
    prompt = REASONING_PROMPT.format(
        task=task,
        plan=json.dumps(plan, indent=2),
        current_step=current_step,
        observations="\n".join(observations[-5:]),
        tools_description=tools_description,
    )
    response = call_llm(prompt, temperature=0.3)
    parsed = _parse_json_from_text(response)

    if isinstance(parsed, dict):
        return parsed

    logger.warning("Failed to parse reasoning response")
    return {
        "thought": "Unable to determine next action",
        "action": "final_answer",
        "action_input": {
            "answer": "I was unable to complete the reasoning process."
        },
        "confidence": 0.0,
    }


# =========================================================================
# Self-Reflection
# =========================================================================

def reflect_on_action(
    task: str,
    action: str,
    action_input: Dict,
    result: Dict,
    current_step: int,
) -> Dict:
    """Self-reflect on the action just taken and its results."""
    result_str = json.dumps(result, indent=2, default=str)
    if len(result_str) > 2000:
        result_str = result_str[:2000] + "\n... (truncated)"

    prompt = REFLECTION_PROMPT.format(
        task=task,
        action=action,
        action_input=json.dumps(action_input, default=str),
        result=result_str,
        current_step=current_step,
    )
    response = call_llm(prompt, temperature=0.2)
    parsed = _parse_json_from_text(response)

    if isinstance(parsed, dict):
        return parsed

    logger.warning("Failed to parse reflection response")
    return {
        "effectiveness": "unknown",
        "relevance": "unknown",
        "insight": "Unable to reflect",
        "adjustment": None,
        "confidence": 0.5,
        "should_continue": True,
    }


# =========================================================================
# Synthesis
# =========================================================================

def synthesize_answer(task: str, observations: List[str]) -> str:
    """Synthesise all observations into a coherent final answer."""
    prompt = SYNTHESIS_PROMPT.format(
        task=task,
        observations="\n\n".join(observations),
    )
    return call_llm(prompt, temperature=0.5)
