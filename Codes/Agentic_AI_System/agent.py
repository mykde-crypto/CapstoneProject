"""
Main Agent Orchestrator — ReAct (Reasoning + Acting) loop.

The AgenticAI class drives the full workflow:
  Plan  ->  Reason  ->  Act (tool call)  ->  Observe  ->  Reflect  ->  repeat
  ...  ->  Synthesise  ->  Evaluate
"""

import json
import logging
import time
from typing import Dict, Any, List

from config import MAX_REASONING_STEPS, CONFIDENCE_THRESHOLD
from tools import execute_tool, get_tools_description, TOOL_REGISTRY
from reasoning import (
    create_plan,
    reason_next_action,
    reflect_on_action,
    synthesize_answer,
)
from evaluation import (
    evaluate_response,
    compute_execution_metrics,
    generate_evaluation_report,
)

logger = logging.getLogger(__name__)


class AgenticAI:
    """Autonomous AI Agent with reasoning, tool-calling, and self-reflection."""

    def __init__(self):
        self.tools_description = get_tools_description()
        self._reset()

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------
    def _reset(self):
        """Clear state for a new task."""
        self.reasoning_trace: List[Dict] = []
        self.reflections: List[Dict] = []
        self.observations: List[str] = []
        self.tools_used: List[str] = []
        self.current_plan: List[Dict] = []

    @staticmethod
    def _observation_from_result(step: int, action: str, result: Dict) -> str:
        """Create a short observation string from a tool result."""
        obs = (
            f"[Step {step}] Tool: {action} | "
            f"Result keys: {list(result.keys()) if isinstance(result, dict) else 'N/A'}"
        )
        if isinstance(result, dict):
            if "error" in result:
                obs += f" | Error: {result['error']}"
            elif "context" in result:
                obs += f" | Found {result.get('chunks_found', 0)} chunks"
            elif "content" in result:
                obs += f" | File: {result.get('total_lines', '?')} lines"
            elif "entries" in result:
                obs += f" | Directory: {result.get('total_count', '?')} entries"
        return obs

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------
    def run(self, task: str, verbose: bool = True) -> Dict[str, Any]:
        """Execute a complete agentic workflow for *task* and return results."""
        self._reset()
        start_time = time.time()

        if verbose:
            print(f"\n{'=' * 70}")
            print("AGENTIC AI SYSTEM - Processing Task")
            print(f"{'=' * 70}")
            print(f"Task: {task}\n")

        # Phase 1 — Planning -------------------------------------------------
        if verbose:
            print("[Phase 1] Planning...")
        self.current_plan = create_plan(task, self.tools_description)

        if verbose:
            for step in self.current_plan:
                print(
                    f"  Step {step.get('step', '?')}: {step.get('action', 'N/A')}"
                )
                if step.get("tool"):
                    print(f"    -> Tool: {step['tool']}")

        # Phase 2 — ReAct Loop ------------------------------------------------
        if verbose:
            print(
                f"\n[Phase 2] ReAct Loop (max {MAX_REASONING_STEPS} steps)..."
            )

        step_count = 0
        final_answer = None

        for _ in range(MAX_REASONING_STEPS):
            step_count += 1
            if verbose:
                print(f"\n  --- Step {step_count} ---")

            # Reason ----------------------------------------------------------
            reasoning = reason_next_action(
                task,
                self.current_plan,
                step_count,
                self.observations,
                self.tools_description,
            )
            self.reasoning_trace.append(reasoning)

            thought = reasoning.get("thought", "")
            action = reasoning.get("action", "final_answer")
            action_input = reasoning.get("action_input", {})
            confidence = reasoning.get("confidence", 0.0)

            if verbose:
                print(f"  Thought:    {thought[:120]}...")
                print(f"  Action:     {action} (confidence: {confidence:.2f})")

            # Final-answer exit ------------------------------------------------
            if action == "final_answer":
                final_answer = action_input.get("answer", "No answer provided.")
                if verbose:
                    print("  >> Final answer reached!")
                break

            # Skip no-op actions (e.g., "null", "none", "analyze") ------------
            if action in ("null", "none", "None", "") or action not in TOOL_REGISTRY:
                obs = (
                    f"[Step {step_count}] Reasoning-only step "
                    f"(no tool call): {thought[:200]}"
                )
                self.observations.append(obs)
                if verbose:
                    print(f"  Observation: {obs[:120]}")
                continue

            # Act — execute tool ----------------------------------------------
            result = execute_tool(action, **action_input)
            self.tools_used.append(action)

            # Observe ---------------------------------------------------------
            obs = self._observation_from_result(step_count, action, result)
            self.observations.append(obs)

            if verbose:
                print(f"  Observation: {obs}")

            # Attach full context / content for synthesis
            if isinstance(result, dict):
                for key in ("context", "content"):
                    if key in result:
                        self.observations.append(
                            f"[{key.title()} from step {step_count}]: "
                            f"{str(result[key])[:1500]}"
                        )
                        break

            # Reflect ---------------------------------------------------------
            reflection = reflect_on_action(
                task, action, action_input, result, step_count
            )
            self.reflections.append(reflection)

            if verbose:
                eff = reflection.get("effectiveness", "?")
                conf = reflection.get("confidence", 0)
                print(
                    f"  Reflection:  effectiveness={eff}, confidence={conf:.2f}"
                )
                insight = reflection.get("insight", "")
                if insight:
                    print(f"     Insight: {insight[:100]}")

            # Early-stop conditions -------------------------------------------
            if not reflection.get("should_continue", True):
                if verbose:
                    print("  >> Reflection suggests stopping — moving to synthesis")
                break

            if confidence >= CONFIDENCE_THRESHOLD and step_count >= 2:
                if verbose:
                    print("  >> High confidence reached — moving to synthesis")
                break

        # Phase 3 — Synthesis -------------------------------------------------
        if verbose:
            print(f"\n[Phase 3] Synthesis...")

        if final_answer is None:
            final_answer = synthesize_answer(task, self.observations)

        end_time = time.time()

        # Phase 4 — Evaluation ------------------------------------------------
        if verbose:
            print("[Phase 4] Evaluation...")

        sources: List[str] = []
        for trace in self.reasoning_trace:
            if trace.get("action") == "knowledge_search":
                ai = trace.get("action_input", {})
                if isinstance(ai, dict) and "query" in ai:
                    sources.append(ai["query"])

        quality_eval = evaluate_response(
            task, final_answer, sources, self.reasoning_trace
        )

        exec_metrics = compute_execution_metrics(
            start_time, end_time, step_count, self.tools_used, self.reflections
        )

        report = generate_evaluation_report(
            task, final_answer, quality_eval, exec_metrics
        )

        if verbose:
            print(f"\n{report}")
            print(f"\nFinal Answer:\n{'-' * 70}")
            print(final_answer)
            print(f"{'-' * 70}")

        return {
            "task": task,
            "answer": final_answer,
            "plan": self.current_plan,
            "reasoning_trace": self.reasoning_trace,
            "reflections": self.reflections,
            "observations": self.observations,
            "tools_used": self.tools_used,
            "quality_evaluation": quality_eval,
            "execution_metrics": exec_metrics,
            "evaluation_report": report,
        }
