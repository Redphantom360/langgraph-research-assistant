"""Typed state schema and reducers for the LangGraph Research Assistant Agent."""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


def merge_sources(
    existing: list[dict[str, Any]] | None,
    new_items: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Deduplicate sources across turns while keeping stable 1-based citation IDs.

    Why a custom reducer?
    In a multi-turn research conversation persisted in SQLite, Turn 2 may retrieve
    a document already cited as [1] in Turn 1. Deduplicating by canonical location
    prevents duplicate entries in the bibliography and preserves consistent numbering.
    """
    merged: list[dict[str, Any]] = list(existing or [])
    seen_locations: set[str] = {
        str(item.get("location", "")).strip().lower() for item in merged
    }

    for item in new_items or []:
        loc = str(item.get("location", "")).strip()
        loc_key = loc.lower()
        if not loc_key or loc_key in seen_locations:
            continue
        seen_locations.add(loc_key)
        numbered = dict(item)
        numbered["id"] = len(merged) + 1
        merged.append(numbered)

    return merged


class ResearchPlan(BaseModel):
    """Structured output produced by the Planner node."""

    needs_research: bool = Field(
        description=(
            "True if external tools (knowledge base, web search, webpage fetch) are "
            "needed. False if this is a greeting, empty/unclear prompt, or direct "
            "follow-up fully answerable from prior conversation memory."
        )
    )
    reasoning: str = Field(
        description="Brief 1-sentence rationale for the routing decision."
    )
    sub_queries: list[str] = Field(
        default_factory=list,
        description="1 to 3 focused search sub-queries when needs_research is True.",
    )
    recommended_tools: list[str] = Field(
        default_factory=list,
        description=(
            "Subset of ['search_knowledge_base', 'web_search', 'fetch_webpage'] "
            "recommended for this query."
        ),
    )


class ResearchEvaluation(BaseModel):
    """Structured output produced by the Evaluator node."""

    sufficient: bool = Field(
        description="True when collected findings can answer the query with citations."
    )
    next_action: Literal["respond", "research_more", "fallback"] = Field(
        description=(
            "'respond' if evidence is sufficient, 'fallback' if a tool failed and an "
            "alternative tool should be tried, or 'research_more' if key gaps remain."
        )
    )
    notes: str = Field(
        description="Short explanation of coverage, missing gaps, or recovery step."
    )
    refined_query: str = Field(
        default="",
        description="Refined query to run if next_action is 'research_more' or 'fallback'.",
    )


class AgentState(TypedDict, total=False):
    """Shared state flowing through every node in the LangGraph state machine.

    Fields using `Annotated[..., reducer]` accumulate across turns and persist
    automatically in SQLite via LangGraph's SqliteSaver checkpointer.
    """

    # Persistent multi-turn memory (accumulated via reducers)
    messages: Annotated[list[BaseMessage], add_messages]
    findings: Annotated[list[dict[str, Any]], operator.add]
    sources: Annotated[list[dict[str, Any]], merge_sources]
    error_log: Annotated[list[dict[str, Any]], operator.add]

    # Current-turn working memory (reset at the start of each turn by planner_node)
    current_query: str
    needs_research: bool
    plan_reasoning: str
    sub_queries: list[str]
    recommended_tools: list[str]
    target_urls: list[str]
    turn_findings: list[dict[str, Any]]
    turn_tools_used: list[str]
    turn_errors: list[dict[str, Any]]
    iteration: int
    max_iterations: int
    evaluation_status: Literal[
        "sufficient", "needs_more", "fallback", "max_reached", "skipped"
    ]
    evaluation_notes: str
    refined_query: str
    trace: list[dict[str, Any]]
    final_answer: str
