"""Automated test suite verifying LangGraph workflow, tools, SQLite persistence, and error handling."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import ResearchAgent
from src.agent.state import merge_sources
from src.agent.tools import fetch_webpage, search_knowledge_base


@pytest.fixture(autouse=True)
def offline_web_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests deterministic and fast without relying on external internet access."""
    monkeypatch.setenv("ENABLE_LIVE_WEB_SEARCH", "false")
    monkeypatch.setenv("REQUEST_TIMEOUT_SECONDS", "2")


def test_graph_topology_has_five_nodes(tmp_path: Path) -> None:
    agent = ResearchAgent(provider="demo", db_path=tmp_path / "topo.db")
    try:
        graph_nodes = set(agent.graph.get_graph().nodes.keys())
        expected = {"planner", "researcher", "tool_executor", "evaluator", "responder"}
        assert expected.issubset(graph_nodes)
        mermaid = agent.get_mermaid_diagram()
        assert "planner" in mermaid and "evaluator" in mermaid
    finally:
        agent.close()


def test_knowledge_base_tool_retrieves_cited_chunks() -> None:
    raw = search_knowledge_base.invoke({"query": "LangGraph SqliteSaver checkpointing", "max_results": 3})
    payload = json.loads(raw)
    assert payload["status"] == "ok"
    assert len(payload["results"]) >= 1
    assert any("langgraph_agent_patterns.md" in r["location"] for r in payload["results"])


def test_fetch_webpage_handles_invalid_and_unreachable_urls() -> None:
    bad_scheme = json.loads(fetch_webpage.invoke({"url": "ftp://invalid-scheme"}))
    assert bad_scheme["status"] == "error"
    assert bad_scheme["error_type"] == "invalid_url"

    unreachable = json.loads(
        fetch_webpage.invoke({"url": "https://nonexistent.invalid/test-page"})
    )
    assert unreachable["status"] == "error"
    assert unreachable["results"] == []


def test_multi_tool_research_turn_produces_sources_and_citations(tmp_path: Path) -> None:
    agent = ResearchAgent(provider="demo", db_path=tmp_path / "multi.db")
    try:
        res = agent.ask(
            "How do AI agents unify ERP, WMS, and MES workflows?",
            thread_id="t-multi",
        )
        assert "search_knowledge_base" in res.tools_used
        assert "web_search" in res.tools_used
        assert len(res.sources) >= 1
        assert "[1]" in res.answer
        assert "### Sources" in res.answer
    finally:
        agent.close()


def test_sqlite_persistence_across_restarts_and_followup_bypass(tmp_path: Path) -> None:
    db_file = tmp_path / "persist.db"

    # Turn 1 on first ResearchAgent instance
    agent_1 = ResearchAgent(provider="demo", db_path=db_file)
    r1 = agent_1.ask(
        "Explain LangGraph planner researcher evaluator architecture patterns.",
        thread_id="thread-persist",
    )
    assert len(r1.sources) >= 1
    agent_1.close()

    # Turn 2 on a brand-new ResearchAgent instance pointing to the same SQLite DB
    agent_2 = ResearchAgent(provider="demo", db_path=db_file)
    try:
        assert "thread-persist" in agent_2.list_threads()
        r2 = agent_2.ask(
            "Summarize the key takeaways from those sources into bullet points.",
            thread_id="thread-persist",
        )
        # Planner should bypass researcher -> responder directly using persisted state
        assert r2.needs_research is False
        assert r2.tools_used == []
        node_sequence = [step["node"] for step in r2.trace]
        assert node_sequence == ["planner", "responder"]
        assert len(r2.sources) >= len(r1.sources)
        assert "[1]" in r2.answer
    finally:
        agent_2.close()


def test_broken_url_triggers_evaluator_fallback_recovery_loop(tmp_path: Path) -> None:
    agent = ResearchAgent(provider="demo", db_path=tmp_path / "error_recovery.db")
    try:
        res = agent.ask(
            "Fetch https://nonexistent.invalid/doc and explain LLM tool error handling.",
            thread_id="thread-error",
        )
        # Pass 1 fails on fetch_webpage -> Evaluator triggers fallback -> Pass 2 recovers via KB
        assert res.iteration_count == 2
        assert "fetch_webpage" in res.tools_used
        assert "search_knowledge_base" in res.tools_used
        assert any(err["tool"] == "fetch_webpage" for err in res.errors)
        assert len(res.sources) >= 1
        assert "Handled Error" in res.answer
        assert "### Sources" in res.answer
    finally:
        agent.close()


def test_empty_input_handled_gracefully(tmp_path: Path) -> None:
    agent = ResearchAgent(provider="demo", db_path=tmp_path / "empty.db")
    try:
        res = agent.ask("   ", thread_id="thread-empty")
        assert res.needs_research is False
        assert any(err["error_type"] == "empty_query" for err in res.errors)
        assert "research topic" in res.answer.lower()
    finally:
        agent.close()


def test_source_deduplication_preserves_stable_ids() -> None:
    batch1 = [
        {"title": "Doc A", "location": "knowledge_base/a.md#intro", "tool": "search_knowledge_base"},
        {"title": "Doc B", "location": "https://example.com/b", "tool": "web_search"},
    ]
    merged1 = merge_sources([], batch1)
    assert [s["id"] for s in merged1] == [1, 2]

    batch2 = [
        {"title": "Doc A Duplicate", "location": "KNOWLEDGE_BASE/a.md#intro", "tool": "search_knowledge_base"},
        {"title": "Doc C", "location": "https://example.com/c", "tool": "web_search"},
    ]
    merged2 = merge_sources(merged1, batch2)
    assert len(merged2) == 3
    assert [s["id"] for s in merged2] == [1, 2, 3]
    assert merged2[0]["title"] == "Doc A"


def test_max_iterations_caps_research_loop(tmp_path: Path) -> None:
    agent = ResearchAgent(
        provider="demo",
        db_path=tmp_path / "cap.db",
        max_iterations=1,
    )
    try:
        res = agent.ask(
            "Fetch https://nonexistent.invalid/only-url",
            thread_id="thread-cap",
        )
        assert res.iteration_count == 1
        assert any(err["tool"] == "fetch_webpage" for err in res.errors)
    finally:
        agent.close()
