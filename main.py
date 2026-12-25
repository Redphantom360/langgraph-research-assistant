"""Interactive Rich CLI for the LangGraph Research Assistant Agent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

# Allow running directly as `python main.py`
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.agent import ResearchAgent, TurnResult

console = Console()


def render_turn_result(result: TurnResult, show_trace: bool = True) -> None:
    """Display the LangGraph trace, cited answer, and any handled errors cleanly."""
    if show_trace and result.trace:
        trace_lines = [
            f"[bold cyan]{step['node']}[/bold cyan]: {step['summary']}"
            for step in result.trace
        ]
        console.print(
            Panel(
                "\n".join(trace_lines),
                title=(
                    f"LangGraph Execution Trace | thread='{result.thread_id}' | "
                    f"tools={result.tools_used or ['memory']} | passes={result.iteration_count}"
                ),
                border_style="cyan",
            )
        )

    console.print(
        Panel(
            Markdown(result.answer or "(Empty response)"),
            title="Research Assistant",
            border_style="green",
        )
    )

    if result.errors:
        err_lines = [
            f"- [yellow]{e.get('tool', 'system')}[/yellow] "
            f"([bold]{e.get('error_type', 'error')}[/bold]): {e.get('message', '')}"
            for e in result.errors
        ]
        console.print(
            Panel(
                "\n".join(err_lines),
                title="Gracefully Handled Errors",
                border_style="yellow",
            )
        )


def render_sources_table(sources: list[dict]) -> None:
    if not sources:
        console.print("[dim]No sources collected in this thread yet.[/dim]")
        return
    table = Table(title="Persisted Session Sources", show_lines=True)
    table.add_column("ID", style="bold cyan", width=4)
    table.add_column("Title", style="bold")
    table.add_column("Tool", style="magenta", width=22)
    table.add_column("Location / URL", style="green")
    for src in sources:
        table.add_row(
            f"[{src.get('id')}]",
            str(src.get("title", "")),
            str(src.get("tool", "")),
            str(src.get("location", "")),
        )
    console.print(table)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LangGraph Research Assistant Agent (CLI)"
    )
    parser.add_argument(
        "--thread",
        default="default",
        help="Persistent SQLite session thread ID (default: 'default').",
    )
    parser.add_argument(
        "--provider",
        default=None,
        choices=["auto", "gemini", "openai", "groq", "demo"],
        help="LLM provider override (default: auto-detect from .env).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run in zero-API-key offline demo mode.",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="Run a single query and exit instead of entering interactive mode.",
    )
    parser.add_argument(
        "--graph",
        action="store_true",
        help="Print the compiled LangGraph Mermaid diagram and exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    provider = "demo" if args.demo else args.provider
    agent = ResearchAgent(provider=provider)

    try:
        if args.graph:
            console.print(Panel(agent.get_mermaid_diagram(), title="LangGraph Mermaid"))
            return

        info = agent.provider_info
        mode_tag = (
            f"[bold green]LIVE ({info.provider}: {info.model})[/bold green]"
            if info.is_live
            else f"[bold yellow]DEMO MODE ({info.reason})[/bold yellow]"
        )

        if args.query is not None:
            result = agent.ask(args.query, thread_id=args.thread)
            render_turn_result(result)
            return

        console.print(
            Panel(
                f"Provider: {mode_tag}\n"
                f"SQLite Checkpoints: [cyan]{agent.db_path}[/cyan]\n"
                f"Active Thread: [bold magenta]{args.thread}[/bold magenta]\n\n"
                "Commands: [bold]/sources[/bold], [bold]/trace[/bold], "
                "[bold]/threads[/bold], [bold]/thread <id>[/bold], "
                "[bold]/graph[/bold], [bold]/exit[/bold]",
                title="LangGraph Research Assistant Agent",
                border_style="bright_blue",
            )
        )

        thread_id = args.thread
        last_result: TurnResult | None = None

        while True:
            try:
                user_input = console.input(f"\n[bold blue][{thread_id}] You > [/bold blue]")
            except (KeyboardInterrupt, EOFError):
                console.print("\n[dim]Session saved in SQLite. Goodbye![/dim]")
                break

            cmd = user_input.strip()
            if cmd.lower() in {"/exit", "/quit", "exit", "quit"}:
                console.print("[dim]Session saved in SQLite. Goodbye![/dim]")
                break
            if cmd.lower() == "/sources":
                state = agent.get_thread_state(thread_id)
                render_sources_table(state.get("sources", []))
                continue
            if cmd.lower() == "/trace":
                if last_result:
                    for step in last_result.trace:
                        console.print(f"- [cyan]{step['node']}[/cyan]: {step['summary']}")
                else:
                    console.print("[dim]No turn executed yet in this CLI session.[/dim]")
                continue
            if cmd.lower() == "/threads":
                threads = agent.list_threads()
                console.print(
                    f"Saved SQLite threads: [cyan]{threads or ['(none yet)']}[/cyan]"
                )
                continue
            if cmd.lower().startswith("/thread "):
                new_id = cmd.split(" ", 1)[1].strip()
                if new_id:
                    thread_id = new_id
                    state = agent.get_thread_state(thread_id)
                    msg_count = len(state.get("messages", []))
                    src_count = len(state.get("sources", []))
                    console.print(
                        f"Switched to thread [bold magenta]{thread_id}[/bold magenta] "
                        f"({msg_count} messages, {src_count} saved sources)."
                    )
                continue
            if cmd.lower() == "/graph":
                console.print(Panel(agent.get_mermaid_diagram(), title="LangGraph Mermaid"))
                continue

            with console.status("[bold cyan]Running LangGraph research workflow...[/bold cyan]"):
                last_result = agent.ask(user_input, thread_id=thread_id)
            render_turn_result(last_result)
    finally:
        agent.close()


if __name__ == "__main__":
    main()
