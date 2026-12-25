"""LangGraph StateGraph construction and SQLite-persisted ResearchAgent runner."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from .llm import ProviderInfo, create_chat_model, resolve_provider
from .nodes import make_nodes, route_after_evaluator, route_after_planner
from .state import AgentState


@dataclass
class TurnResult:
    """Structured result returned after running one conversation turn."""

    thread_id: str
    query: str
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    tools_used: list[str] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    iteration_count: int = 0
    needs_research: bool = True
    provider_info: ProviderInfo | None = None


def build_research_graph(
    llm: Any | None,
    provider_info: ProviderInfo,
    checkpointer: Any | None = None,
) -> Any:
    """Assemble and compile the 5-node cyclic LangGraph workflow."""
    nodes = make_nodes(llm=llm, provider_info=provider_info)

    builder = StateGraph(AgentState)
    builder.add_node("planner", nodes["planner"])
    builder.add_node("researcher", nodes["researcher"])
    builder.add_node("tool_executor", nodes["tool_executor"])
    builder.add_node("evaluator", nodes["evaluator"])
    builder.add_node("responder", nodes["responder"])

    # Entry edge
    builder.add_edge(START, "planner")

    # Conditional edge 1: research vs. direct memory follow-up
    builder.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "researcher": "researcher",
            "responder": "responder",
        },
    )

    # Tool execution pipeline
    builder.add_edge("researcher", "tool_executor")
    builder.add_edge("tool_executor", "evaluator")

    # Conditional edge 2: loop back for fallback / deeper search vs. synthesize
    builder.add_conditional_edges(
        "evaluator",
        route_after_evaluator,
        {
            "researcher": "researcher",
            "responder": "responder",
        },
    )

    # Exit edge
    builder.add_edge("responder", END)

    return builder.compile(checkpointer=checkpointer)


class ResearchAgent:
    """High-level interface wrapping the compiled LangGraph + SQLite persistence."""

    def __init__(
        self,
        provider: str | None = None,
        db_path: str | Path | None = None,
        max_iterations: int | None = None,
    ) -> None:
        self.provider_info = resolve_provider(provider)
        self.llm = create_chat_model(self.provider_info)
        self.max_iterations = max_iterations or int(
            os.getenv("MAX_RESEARCH_ITERATIONS", "2")
        )

        resolved_db = Path(
            db_path or os.getenv("CHECKPOINT_DB_PATH", "data/checkpoints.db")
        )
        if not resolved_db.is_absolute():
            project_root = Path(__file__).resolve().parents[2]
            resolved_db = project_root / resolved_db
        resolved_db.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = resolved_db

        # Persistent SQLite checkpointer across CLI/Streamlit restarts
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.checkpointer = SqliteSaver(self._conn)
        self.checkpointer.setup()

        self.graph = build_research_graph(
            llm=self.llm,
            provider_info=self.provider_info,
            checkpointer=self.checkpointer,
        )

    def ask(self, query: str, thread_id: str = "default") -> TurnResult:
        """Execute one research turn inside a persistent LangGraph thread."""
        config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 20,
        }
        inputs: dict[str, Any] = {
            "messages": [HumanMessage(content=query)],
            "max_iterations": self.max_iterations,
        }
        final_state = self.graph.invoke(inputs, config=config)

        return TurnResult(
            thread_id=thread_id,
            query=query,
            answer=final_state.get("final_answer", ""),
            sources=final_state.get("sources", []),
            trace=final_state.get("trace", []),
            tools_used=final_state.get("turn_tools_used", []),
            errors=final_state.get("turn_errors", []),
            iteration_count=int(final_state.get("iteration", 0)),
            needs_research=bool(final_state.get("needs_research", True)),
            provider_info=self.provider_info,
        )

    def get_thread_state(self, thread_id: str) -> dict[str, Any]:
        """Inspect persisted LangGraph state for a given thread_id from SQLite."""
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.graph.get_state(config)
        if not snapshot or not snapshot.values:
            return {"messages": [], "sources": [], "findings": [], "error_log": []}
        return dict(snapshot.values)

    def list_threads(self) -> list[str]:
        """List all persisted conversation thread_ids stored in SQLite."""
        try:
            cur = self._conn.execute(
                "SELECT DISTINCT thread_id FROM checkpoints ORDER BY thread_id"
            )
            return [row[0] for row in cur.fetchall()]
        except sqlite3.Error:
            return []

    def get_mermaid_diagram(self) -> str:
        """Export the compiled LangGraph topology as Mermaid syntax."""
        return self.graph.get_graph().draw_mermaid()

    def close(self) -> None:
        """Close the underlying SQLite connection cleanly."""
        try:
            self._conn.close()
        except Exception:
            pass
