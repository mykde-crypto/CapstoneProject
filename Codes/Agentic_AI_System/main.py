"""
Main entry point for the Modern Agentic AI System.

Usage:
    python main.py                 # Run the demo showcase (3 tasks)
    python main.py --interactive   # Interactive mode — enter tasks freely
"""

import sys
import logging

from config import LOG_FILE, LOGS_DIR, DEMO_TASKS
from agent import AgenticAI
from post_generator import generate_and_save_post


# =========================================================================
# Logging Setup
# =========================================================================

def setup_logging():
    """Configure file + console logging."""
    LOGS_DIR.mkdir(exist_ok=True)

    fmt = logging.Formatter(
        "%(asctime)s | %(name)-20s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.WARNING)
    ch.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(fh)
    root.addHandler(ch)


# =========================================================================
# Demo Mode
# =========================================================================

def run_demo():
    """Run the demo showcasing the agentic system on predefined tasks."""
    setup_logging()
    logger = logging.getLogger(__name__)

    print("=" * 70)
    print("  MODERN AGENTIC AI SYSTEM — Demo Showcase")
    print("  Built for Ciklum AI Academy Capstone Project")
    print("=" * 70)

    agent = AgenticAI()
    results = []

    for i, task in enumerate(DEMO_TASKS, 1):
        print(f"\n\n{'#' * 70}")
        print(f"# DEMO TASK {i}/{len(DEMO_TASKS)}")
        print(f"{'#' * 70}")

        result = agent.run(task, verbose=True)
        results.append(result)

        score = result["quality_evaluation"].get("overall_score", "N/A")
        print(f"\n* Task {i} completed | Score: {score}")

    # ---- Summary --------------------------------------------------------
    print(f"\n\n{'=' * 70}")
    print("DEMO SUMMARY")
    print(f"{'=' * 70}")

    for i, result in enumerate(results, 1):
        ev = result["quality_evaluation"]
        mx = result["execution_metrics"]
        print(f"\n  Task {i}:")
        print(f"    Overall Score : {ev.get('overall_score', 'N/A')}")
        print(f"    Time          : {mx.get('execution_time_seconds', 0):.1f}s")
        print(f"    Steps         : {mx.get('total_reasoning_steps', 0)}")
        print(
            f"    Tools         : {', '.join(mx.get('unique_tools_used', []))}"
        )

    avg = sum(
        r["quality_evaluation"].get("overall_score", 0) for r in results
    ) / len(results)
    print(f"\n  Average Score: {avg:.2f}")

    # ---- Agent Post -----------------------------------------------------
    print(f"\n\n{'=' * 70}")
    print("GENERATING AGENT POST...")
    print(f"{'=' * 70}")

    post = generate_and_save_post()
    print(f"\n{post}")
    print("\n* Post saved to agent_posts.log")

    print(f"\n{'=' * 70}")
    print("DEMO COMPLETE")
    print(f"{'=' * 70}")

    return results


# =========================================================================
# Interactive Mode
# =========================================================================

def interactive_mode():
    """Run the agent in interactive mode — the user types tasks freely."""
    setup_logging()

    print("=" * 70)
    print("  AGENTIC AI SYSTEM — Interactive Mode")
    print("  Type 'quit' to exit, 'post' to generate a social post")
    print("=" * 70)

    agent = AgenticAI()

    while True:
        try:
            task = input("\nEnter task: ").strip()

            if not task:
                continue

            if task.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break

            if task.lower() == "post":
                print("\nGenerating agent post...")
                post = generate_and_save_post()
                print(f"\n{post}")
                continue

            agent.run(task, verbose=True)

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")


# =========================================================================
# Entry Point
# =========================================================================

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        interactive_mode()
    else:
        run_demo()
