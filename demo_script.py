"""Scripted 3-turn demo showcasing multi-tool research, SQLite persistence, and error recovery.

Run:
    python demo_script.py          # Uses configured .env LLM or auto-falls back to demo mode
    python demo_script.py --demo   # Forces deterministic zero-API-key mode
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

sys.path.insert(0, str(Path(__file__).resolve().parent))

from main import render_sources_table, render_turn_result
from src.agent import ResearchAgent

console = Console()


def run_demo(provider: str | None = None) -> None:
    db_path = Path(__file__).resolve().parent / "data" / "demo_checkpoints.db"
    if db_path.exists():
        db_path.unlink()

    thread_id = "sudu-demo-session"

    console.print(
        Panel(
            "Demonstrating:\n"
            "  1. Multi-step research invoking multiple tools + grounded citations\n"
            "  2. True SQLite state persistence across a simulated process restart\n"
            "  3. Graceful error handling & Evaluator fallback loop on a broken URL",
            title="LangGraph Research Assistant — Automated End-to-End Demo",
            border_style="bright_blue",
        )
    )

    # --- TURN 1: Multi-tool research query ---
    agent_v1 = ResearchAgent(provider=provider, db_path=db_path)
    console.rule("[bold cyan]TURN 1: Multi-Step Research Query (Multiple Tools)[/bold cyan]")
    q1 = "How do LangGraph agents unify ERP, WMS, and MES workflows with grounded citations?"
    console.print(f"[bold]User:[/bold] {q1}\n")
    r1 = agent_v1.ask(q1, thread_id=thread_id)
    render_turn_result(r1)
    agent_v1.close()

    # --- SIMULATE PROCESS RESTART -> TURN 2: Follow-up using persisted SQLite state ---
    console.rule(
        "[bold magenta]SIMULATED RESTART -> TURN 2: Multi-Turn Follow-Up From SQLite[/bold magenta]"
    )
    agent_v2 = ResearchAgent(provider=provider, db_path=db_path)
    q2 = "Summarize the key takeaways from those sources into 3 concise bullet points."
    console.print(f"[bold]User:[/bold] {q2}\n")
    r2 = agent_v2.ask(q2, thread_id=thread_id)
    render_turn_result(r2)

    # --- TURN 3: Broken URL triggering graceful error recovery loop ---
    console.rule(
        "[bold yellow]TURN 3: Broken URL -> Graceful Error Handling & Fallback Recovery[/bold yellow]"
    )
    q3 = (
        "Fetch https://nonexistent.invalid/report and explain how LangGraph agents "
        "handle tool errors gracefully."
    )
    console.print(f"[bold]User:[/bold] {q3}\n")
    r3 = agent_v2.ask(q3, thread_id=thread_id)
    render_turn_result(r3)

    state = agent_v2.get_thread_state(thread_id)
    render_sources_table(state.get("sources", []))
    agent_v2.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="Force offline demo mode.")
    parser.add_argument("--provider", default=None, help="Override provider.")
    args = parser.parse_args()
    run_demo(provider="demo" if args.demo else args.provider)
