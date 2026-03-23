"""
Evaluation Framework for the Agentic AI System.

Provides:
- LLM-as-judge quality evaluation (relevance, accuracy, clarity, depth, completeness).
- Execution metrics (time, steps, tool usage, reflection confidence).
- Human-readable evaluation report generation.
"""

import json
import logging
from typing import Dict, List, Any

from reasoning import call_llm

logger = logging.getLogger(__name__)

# =========================================================================
# Evaluation Prompt
# =========================================================================

EVALUATION_PROMPT = """\
Evaluate the following AI agent response on these criteria.
Score each from 0.0 to 1.0.

Task: {task}
Agent's Answer: {answer}
Sources Used: {sources}
Reasoning Steps Taken: {steps_taken}

Criteria:
1. Relevance  – Does the answer directly address the task?
2. Accuracy   – Is the information factually correct and well-sourced?
3. Clarity    – Is the answer clear, well-structured, and easy to understand?
4. Reasoning Depth – Did the agent show thoughtful analysis and reflection?
5. Completeness    – Does the answer cover the key aspects of the task?

Respond with a JSON object:
{{
    "relevance": 0.0,
    "accuracy": 0.0,
    "clarity": 0.0,
    "reasoning_depth": 0.0,
    "completeness": 0.0,
    "overall_score": 0.0,
    "strengths": ["..."],
    "improvements": ["..."],
    "summary": "brief evaluation summary"
}}"""


# =========================================================================
# Quality Evaluation (LLM-as-Judge)
# =========================================================================

def evaluate_response(
    task: str,
    answer: str,
    sources: List[str],
    reasoning_trace: List[Dict],
) -> Dict[str, Any]:
    """Evaluate agent response quality using the LLM as an impartial judge."""
    steps_summary = []
    for step in reasoning_trace:
        steps_summary.append(
            f"- {step.get('action', 'unknown')}: "
            f"{step.get('thought', '')[:100]}"
        )

    prompt = EVALUATION_PROMPT.format(
        task=task,
        answer=answer[:3000],
        sources=", ".join(sources) if sources else "None",
        steps_taken="\n".join(steps_summary),
    )

    try:
        response = call_llm(prompt, temperature=0.1)
        start = response.find("{")
        end = response.rfind("}") + 1
        if start >= 0 and end > start:
            evaluation = json.loads(response[start:end])
            logger.info(
                "Evaluation complete — Overall score: %s",
                evaluation.get("overall_score", "N/A"),
            )
            return evaluation
    except Exception as e:
        logger.error("Evaluation failed: %s", e)

    return {
        "relevance": 0.0,
        "accuracy": 0.0,
        "clarity": 0.0,
        "reasoning_depth": 0.0,
        "completeness": 0.0,
        "overall_score": 0.0,
        "strengths": [],
        "improvements": ["Evaluation could not be completed"],
        "summary": "Evaluation failed",
    }


# =========================================================================
# Execution Metrics
# =========================================================================

def compute_execution_metrics(
    start_time: float,
    end_time: float,
    reasoning_steps: int,
    tools_used: List[str],
    reflections: List[Dict],
) -> Dict[str, Any]:
    """Compute quantitative execution-performance metrics."""
    duration = end_time - start_time

    avg_confidence = 0.0
    effectiveness_counts: Dict[str, int] = {
        "high": 0,
        "medium": 0,
        "low": 0,
        "unknown": 0,
    }
    for ref in reflections:
        avg_confidence += ref.get("confidence", 0)
        eff = ref.get("effectiveness", "unknown")
        effectiveness_counts[eff] = effectiveness_counts.get(eff, 0) + 1

    if reflections:
        avg_confidence /= len(reflections)

    return {
        "execution_time_seconds": round(duration, 2),
        "total_reasoning_steps": reasoning_steps,
        "unique_tools_used": list(set(tools_used)),
        "total_tool_calls": len(tools_used),
        "total_reflections": len(reflections),
        "avg_reflection_confidence": round(avg_confidence, 4),
        "effectiveness_distribution": effectiveness_counts,
    }


# =========================================================================
# Human-Readable Report
# =========================================================================

def generate_evaluation_report(
    task: str,
    answer: str,
    quality_eval: Dict,
    exec_metrics: Dict,
) -> str:
    """Generate a formatted evaluation report suitable for the console."""
    lines: List[str] = []
    lines.append("=" * 70)
    lines.append("AGENT EVALUATION REPORT")
    lines.append("=" * 70)
    lines.append(f"\nTask: {task}")
    lines.append("\n--- Quality Scores ---")

    for criterion in [
        "relevance",
        "accuracy",
        "clarity",
        "reasoning_depth",
        "completeness",
    ]:
        score = quality_eval.get(criterion, 0)
        filled = int(score * 20)
        bar = "#" * filled + "." * (20 - filled)
        lines.append(f"  {criterion:<18} [{bar}] {score:.2f}")

    overall = quality_eval.get("overall_score", 0)
    filled = int(overall * 20)
    bar = "#" * filled + "." * (20 - filled)
    lines.append(f"\n  {'OVERALL':<18} [{bar}] {overall:.2f}")

    lines.append("\n--- Execution Metrics ---")
    lines.append(
        f"  Time:             {exec_metrics.get('execution_time_seconds', 0):.1f}s"
    )
    lines.append(
        f"  Reasoning steps:  {exec_metrics.get('total_reasoning_steps', 0)}"
    )
    lines.append(
        f"  Tool calls:       {exec_metrics.get('total_tool_calls', 0)}"
    )
    lines.append(
        f"  Tools used:       {', '.join(exec_metrics.get('unique_tools_used', []))}"
    )
    lines.append(
        f"  Reflections:      {exec_metrics.get('total_reflections', 0)}"
    )
    lines.append(
        f"  Avg confidence:   {exec_metrics.get('avg_reflection_confidence', 0):.2f}"
    )

    if quality_eval.get("strengths"):
        lines.append("\n--- Strengths ---")
        for s in quality_eval["strengths"]:
            lines.append(f"  + {s}")

    if quality_eval.get("improvements"):
        lines.append("\n--- Areas for Improvement ---")
        for imp in quality_eval["improvements"]:
            lines.append(f"  > {imp}")

    lines.append("\n--- Summary ---")
    lines.append(f"  {quality_eval.get('summary', 'No summary available')}")
    lines.append("=" * 70)

    return "\n".join(lines)
