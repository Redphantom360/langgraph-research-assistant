"""LangGraph node implementations and conditional routing functions.

Graph topology:
    START -> planner --(needs_research?)--> researcher -> tool_executor -> evaluator
                |                               ^                              |
                +--------(direct follow-up)-----|----------(needs_more?)-------+
                                                v
                                            responder -> END
"""

from __future__ import annotations

import os
import re
import uuid
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from .llm import ProviderInfo
from .state import AgentState, ResearchEvaluation, ResearchPlan
from .tools import ALL_TOOLS, TOOL_REGISTRY, parse_tool_payload

URL_PATTERN = re.compile(r"https?://[^\s<>\"'\)\]]+", flags=re.IGNORECASE)

GREETING_PATTERNS = {
    "hi", "hello", "hey", "thanks", "thank you", "ok", "okay", "good morning",
    "good afternoon", "good evening", "bye", "goodbye",
}

FOLLOWUP_HINTS = (
    "summarize", "summary", "recap", "compare those", "compare them",
    "based on what", "based on the above", "from above", "earlier",
    "previous", "those sources", "list the sources", "which source",
    "bullet points", "shorter", "simpler", "explain that", "expand on point",
    "what did you find", "key takeaways",
)


def _content_to_text(content: Any) -> str:
    """Normalize plain strings or structured LLM content blocks into clean text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item)
            elif isinstance(item, dict):
                # Skip reasoning/signature-only blocks and extract visible text parts
                block_type = str(item.get("type", "text")).lower()
                if block_type == "text" and item.get("text"):
                    parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content or "").strip()


def _extract_latest_user_query(state: AgentState) -> str:
    """Return the content of the most recent HumanMessage in state."""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            return _content_to_text(msg.content)
    return str(state.get("current_query", "")).strip()


def _strip_urls(text: str) -> str:
    return re.sub(r"\s+", " ", URL_PATTERN.sub(" ", text)).strip()


def _split_sub_queries(query: str) -> list[str]:
    """Generate 1-2 focused sub-queries from a compound research question."""
    cleaned = _strip_urls(query)
    if not cleaned:
        return [query.strip()]
    # Split on clear comparison / multi-part conjunctions when long enough
    for sep in (" vs ", " versus ", " compared to ", " and how "):
        if sep in cleaned.lower() and len(cleaned) > 35:
            parts = re.split(re.escape(sep), cleaned, maxsplit=1, flags=re.IGNORECASE)
            subs = [p.strip(" ?.,") for p in parts if len(p.strip()) >= 6]
            if len(subs) == 2:
                return subs
    return [cleaned]


def _format_recent_history(messages: list[Any], limit: int = 6) -> str:
    lines: list[str] = []
    relevant = [
        m for m in messages if isinstance(m, (HumanMessage, AIMessage)) and m.content
    ][-limit:]
    for msg in relevant:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        text = _content_to_text(msg.content).replace("\n", " ")
        lines.append(f"{role}: {text[:280]}")
    return "\n".join(lines) if lines else "(No prior conversation)"


def _deterministic_plan(
    query: str,
    target_urls: list[str],
    has_prior_findings: bool,
) -> ResearchPlan:
    """Deterministic fallback planner used in demo mode or if live LLM errors."""
    lowered = query.lower().strip(" ?!.")

    if lowered in GREETING_PATTERNS:
        return ResearchPlan(
            needs_research=False,
            reasoning="Greeting or acknowledgement; no tool lookup required.",
            sub_queries=[],
            recommended_tools=[],
        )

    if (
        has_prior_findings
        and not target_urls
        and any(hint in lowered for hint in FOLLOWUP_HINTS)
    ):
        return ResearchPlan(
            needs_research=False,
            reasoning=(
                "Direct follow-up referencing findings already stored in session memory; "
                "routing straight to responder without redundant tool calls."
            ),
            sub_queries=[],
            recommended_tools=[],
        )

    sub_queries = _split_sub_queries(query)
    if target_urls:
        return ResearchPlan(
            needs_research=True,
            reasoning=(
                f"Detected {len(target_urls)} URL(s); will inspect webpage first and "
                "recover via knowledge base if the URL fails."
            ),
            sub_queries=sub_queries,
            recommended_tools=["fetch_webpage", "search_knowledge_base"],
        )

    return ResearchPlan(
        needs_research=True,
        reasoning=(
            "Research query requires grounded evidence; combining local knowledge base "
            "retrieval with live web search."
        ),
        sub_queries=sub_queries,
        recommended_tools=["search_knowledge_base", "web_search"],
    )


def make_nodes(llm: Any | None, provider_info: ProviderInfo) -> dict[str, Any]:
    """Bind the configured LLM (or None for demo mode) to all five LangGraph nodes."""
    max_iter_default = int(os.getenv("MAX_RESEARCH_ITERATIONS", "2"))
    llm_with_tools = llm.bind_tools(ALL_TOOLS) if llm is not None else None

    # -----------------------------------------------------------------------
    # NODE 1: PLANNER
    # -----------------------------------------------------------------------
    def planner_node(state: AgentState) -> dict[str, Any]:
        query = _extract_latest_user_query(state)
        max_iterations = int(state.get("max_iterations") or max_iter_default)
        prior_findings = state.get("findings", [])
        prior_sources = state.get("sources", [])

        # Graceful handling for empty or meaningless prompts
        if not query or len(query.strip()) < 2:
            err = {
                "node": "planner",
                "tool": "input_validation",
                "error_type": "empty_query",
                "message": "Received an empty or too-short research prompt.",
            }
            return {
                "current_query": query,
                "needs_research": False,
                "plan_reasoning": "Input is empty; requesting a valid research topic.",
                "sub_queries": [],
                "recommended_tools": [],
                "target_urls": [],
                "turn_findings": [],
                "turn_tools_used": [],
                "turn_errors": [err],
                "error_log": [err],
                "iteration": 0,
                "max_iterations": max_iterations,
                "evaluation_status": "skipped",
                "evaluation_notes": "Skipped research due to empty input.",
                "refined_query": "",
                "trace": [
                    {
                        "node": "planner",
                        "summary": "Handled empty query gracefully -> routing to responder",
                    }
                ],
            }

        target_urls = URL_PATTERN.findall(query)
        turn_errors: list[dict[str, Any]] = []
        plan: ResearchPlan | None = None

        # Use live LLM structured output when available
        if llm is not None:
            try:
                structured_planner = llm.with_structured_output(ResearchPlan)
                history_text = _format_recent_history(state.get("messages", [])[:-1])
                source_titles = ", ".join(
                    f"[{s['id']}] {s['title']}" for s in prior_sources[-6:]
                ) or "(None yet)"

                planner_prompt = [
                    SystemMessage(
                        content=(
                            "You are the Planner node of a LangGraph Research Assistant. "
                            "Decide whether the user's latest message requires calling "
                            "research tools (search_knowledge_base, web_search, fetch_webpage) "
                            "or can be answered directly from existing conversation memory.\n"
                            "Rules:\n"
                            "- Set needs_research=False ONLY for greetings or direct follow-ups "
                            "that summarize, reformat, or compare findings ALREADY in memory.\n"
                            "- Set needs_research=True for any new research topic, fact lookup, "
                            "or explicit URL to inspect.\n"
                            "- If a URL is present, include 'fetch_webpage' in recommended_tools.\n"
                            "- Otherwise, prefer BOTH 'search_knowledge_base' and 'web_search'."
                        )
                    ),
                    HumanMessage(
                        content=(
                            f"Prior conversation:\n{history_text}\n\n"
                            f"Sources already in session memory: {source_titles}\n\n"
                            f"Latest user request: {query}\n"
                            f"Detected URLs: {target_urls}"
                        )
                    ),
                ]
                plan = structured_planner.invoke(planner_prompt)
            except Exception as exc:
                turn_errors.append(
                    {
                        "node": "planner",
                        "tool": f"llm:{provider_info.provider}",
                        "error_type": type(exc).__name__,
                        "message": (
                            f"Planner LLM call failed ({type(exc).__name__}); "
                            "fell back to deterministic planner."
                        ),
                    }
                )

        if plan is None:
            plan = _deterministic_plan(
                query=query,
                target_urls=target_urls,
                has_prior_findings=bool(prior_findings),
            )

        # Ensure URLs always trigger research even if an LLM hesitates
        if target_urls and not plan.needs_research:
            plan.needs_research = True
            if "fetch_webpage" not in plan.recommended_tools:
                plan.recommended_tools.insert(0, "fetch_webpage")

        route_target = "researcher" if plan.needs_research else "responder"
        trace_entry = {
            "node": "planner",
            "summary": (
                f"Route -> {route_target} | {plan.reasoning} "
                f"(sub-queries: {len(plan.sub_queries)}, tools: {plan.recommended_tools or ['memory']})"
            ),
        }

        update: dict[str, Any] = {
            "current_query": query,
            "needs_research": plan.needs_research,
            "plan_reasoning": plan.reasoning,
            "sub_queries": plan.sub_queries or _split_sub_queries(query),
            "recommended_tools": plan.recommended_tools,
            "target_urls": target_urls,
            "turn_findings": [],
            "turn_tools_used": [],
            "turn_errors": turn_errors,
            "iteration": 0,
            "max_iterations": max_iterations,
            "evaluation_status": "skipped",
            "evaluation_notes": "",
            "refined_query": "",
            "trace": [trace_entry],
        }
        if turn_errors:
            update["error_log"] = list(turn_errors)
        return update

    # -----------------------------------------------------------------------
    # NODE 2: RESEARCHER (Function / Tool Calling)
    # -----------------------------------------------------------------------
    def researcher_node(state: AgentState) -> dict[str, Any]:
        iteration = int(state.get("iteration", 0)) + 1
        query = state.get("current_query", "")
        sub_queries = state.get("sub_queries") or [query]
        target_urls = state.get("target_urls") or []
        used_tools = list(state.get("turn_tools_used", []))
        turn_errors = list(state.get("turn_errors", []))
        eval_status = state.get("evaluation_status", "skipped")
        eval_notes = state.get("evaluation_notes", "")
        refined_query = state.get("refined_query", "").strip()
        trace = list(state.get("trace", []))

        ai_msg: AIMessage | None = None
        new_errors: list[dict[str, Any]] = []

        if llm_with_tools is not None:
            try:
                researcher_messages = [
                    SystemMessage(
                        content=(
                            "You are the Researcher node of a LangGraph Research Assistant. "
                            "Call the most appropriate tools to collect verifiable, citable "
                            "evidence for the user's topic.\n"
                            "Available tools:\n"
                            "1. search_knowledge_base(query): Fast local research docs on "
                            "LangGraph, ERP/WMS/MES AI agents, RAG citations, and tool error handling.\n"
                            "2. web_search(query): Live DuckDuckGo web search for external/recent facts.\n"
                            "3. fetch_webpage(url): Read a specific http(s) URL.\n"
                            "Guidelines:\n"
                            "- On pass 1 without URLs, call BOTH search_knowledge_base and web_search "
                            "to triangulate local and external sources.\n"
                            "- If the user supplied URLs, call fetch_webpage on pass 1.\n"
                            "- If a tool already failed in an earlier pass, DO NOT repeat the exact "
                            "same failing call; use an alternative tool instead."
                        )
                    ),
                    HumanMessage(
                        content=(
                            f"Iteration: {iteration}\n"
                            f"User query: {query}\n"
                            f"Sub-queries: {sub_queries}\n"
                            f"Detected URLs: {target_urls}\n"
                            f"Tools already attempted this turn: {used_tools}\n"
                            f"Previous tool errors: {turn_errors}\n"
                            f"Evaluator feedback ({eval_status}): {eval_notes}\n"
                            f"Refined query suggestion: {refined_query or '(none)'}"
                        )
                    ),
                ]
                candidate = llm_with_tools.invoke(researcher_messages)
                if isinstance(candidate, AIMessage) and getattr(candidate, "tool_calls", None):
                    ai_msg = candidate
            except Exception as exc:
                err = {
                    "node": "researcher",
                    "tool": f"llm:{provider_info.provider}",
                    "error_type": type(exc).__name__,
                    "message": (
                        f"Researcher LLM tool-selection failed ({type(exc).__name__}); "
                        "falling back to deterministic tool dispatch."
                    ),
                }
                new_errors.append(err)

        # Deterministic tool calling (used in demo mode OR as safety fallback)
        if ai_msg is None:
            tool_calls: list[dict[str, Any]] = []
            search_text = refined_query or _strip_urls(sub_queries[0]) or query

            if iteration == 1:
                if target_urls:
                    # Inspect explicit URL(s) first so failures can be recovered cleanly on pass 2
                    for url in target_urls[:2]:
                        tool_calls.append(
                            {
                                "name": "fetch_webpage",
                                "args": {"url": url},
                                "id": f"call_{uuid.uuid4().hex[:8]}",
                                "type": "tool_call",
                            }
                        )
                else:
                    # Multi-tool research pass: local RAG + live web search
                    tool_calls.append(
                        {
                            "name": "search_knowledge_base",
                            "args": {"query": search_text, "max_results": 3},
                            "id": f"call_{uuid.uuid4().hex[:8]}",
                            "type": "tool_call",
                        }
                    )
                    web_q = _strip_urls(sub_queries[-1]) or search_text
                    tool_calls.append(
                        {
                            "name": "web_search",
                            "args": {"query": web_q, "max_results": 3},
                            "id": f"call_{uuid.uuid4().hex[:8]}",
                            "type": "tool_call",
                        }
                    )
            else:
                # Pass 2+: fallback / follow-up recovery pass driven by Evaluator
                fallback_query = search_text or "LangGraph error handling agent architecture"
                if "search_knowledge_base" not in used_tools:
                    tool_calls.append(
                        {
                            "name": "search_knowledge_base",
                            "args": {"query": fallback_query, "max_results": 3},
                            "id": f"call_{uuid.uuid4().hex[:8]}",
                            "type": "tool_call",
                        }
                    )
                if "web_search" not in used_tools:
                    tool_calls.append(
                        {
                            "name": "web_search",
                            "args": {"query": fallback_query, "max_results": 3},
                            "id": f"call_{uuid.uuid4().hex[:8]}",
                            "type": "tool_call",
                        }
                    )
                if not tool_calls:
                    tool_calls.append(
                        {
                            "name": "search_knowledge_base",
                            "args": {"query": fallback_query, "max_results": 3},
                            "id": f"call_{uuid.uuid4().hex[:8]}",
                            "type": "tool_call",
                        }
                    )

            ai_msg = AIMessage(
                content=f"Executing research pass {iteration} with {len(tool_calls)} tool call(s).",
                tool_calls=tool_calls,
            )

        called_names = [tc["name"] for tc in ai_msg.tool_calls]
        trace.append(
            {
                "node": "researcher",
                "summary": f"Pass {iteration}: requested tools {called_names}",
            }
        )

        update: dict[str, Any] = {
            "messages": [ai_msg],
            "iteration": iteration,
            "trace": trace,
        }
        if new_errors:
            update["turn_errors"] = turn_errors + new_errors
            update["error_log"] = new_errors
        return update

    # -----------------------------------------------------------------------
    # NODE 3: TOOL EXECUTOR (Isolated Execution + Graceful Error Handling)
    # -----------------------------------------------------------------------
    def tool_executor_node(state: AgentState) -> dict[str, Any]:
        messages = state.get("messages", [])
        last_ai = next(
            (m for m in reversed(messages) if isinstance(m, AIMessage) and m.tool_calls),
            None,
        )
        trace = list(state.get("trace", []))
        turn_findings = list(state.get("turn_findings", []))
        turn_tools_used = list(state.get("turn_tools_used", []))
        turn_errors = list(state.get("turn_errors", []))

        if last_ai is None:
            trace.append(
                {
                    "node": "tool_executor",
                    "summary": "No tool calls pending; continuing to evaluator.",
                }
            )
            return {"trace": trace}

        tool_messages: list[ToolMessage] = []
        new_findings: list[dict[str, Any]] = []
        new_sources: list[dict[str, Any]] = []
        new_errors: list[dict[str, Any]] = []

        for tc in last_ai.tool_calls:
            tool_name = tc.get("name", "")
            tool_args = tc.get("args", {}) or {}
            call_id = tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"

            if tool_name not in turn_tools_used:
                turn_tools_used.append(tool_name)

            tool_fn = TOOL_REGISTRY.get(tool_name)
            if tool_fn is None:
                err_event = {
                    "node": "tool_executor",
                    "tool": tool_name,
                    "error_type": "unknown_tool",
                    "message": f"Requested unknown tool '{tool_name}'.",
                    "args": tool_args,
                }
                new_errors.append(err_event)
                tool_messages.append(
                    ToolMessage(
                        content=str(err_event),
                        tool_call_id=call_id,
                        name=tool_name or "unknown",
                    )
                )
                continue

            try:
                raw_output = tool_fn.invoke(tool_args)
                if not isinstance(raw_output, str):
                    raw_output = str(raw_output)
                payload = parse_tool_payload(tool_name, raw_output)
            except Exception as exc:
                err_event = {
                    "node": "tool_executor",
                    "tool": tool_name,
                    "error_type": type(exc).__name__,
                    "message": f"Tool '{tool_name}' raised an exception: {exc}",
                    "args": tool_args,
                }
                new_errors.append(err_event)
                tool_messages.append(
                    ToolMessage(
                        content=f'{{"status": "error", "message": "{exc}"}}',
                        tool_call_id=call_id,
                        name=tool_name,
                    )
                )
                continue

            tool_messages.append(
                ToolMessage(content=raw_output, tool_call_id=call_id, name=tool_name)
            )

            status = payload.get("status", "error")
            if status == "error":
                new_errors.append(
                    {
                        "node": "tool_executor",
                        "tool": tool_name,
                        "error_type": payload.get("error_type", "tool_error"),
                        "message": payload.get("message", "Tool execution failed."),
                        "args": tool_args,
                    }
                )
            elif status == "ok":
                for item in payload.get("results", []):
                    finding = {
                        "tool": tool_name,
                        "title": item.get("title", "Untitled Source"),
                        "location": item.get("location", ""),
                        "snippet": item.get("snippet", ""),
                        "query": tool_args.get("query") or tool_args.get("url") or "",
                        "retrieved_at": item.get("retrieved_at", ""),
                    }
                    new_findings.append(finding)
                    new_sources.append(
                        {
                            "title": finding["title"],
                            "location": finding["location"],
                            "tool": tool_name,
                            "snippet": finding["snippet"][:300],
                            "retrieved_at": finding["retrieved_at"],
                        }
                    )

        trace.append(
            {
                "node": "tool_executor",
                "summary": (
                    f"Executed {len(last_ai.tool_calls)} call(s) -> "
                    f"{len(new_findings)} finding(s), {len(new_errors)} handled error(s)"
                ),
            }
        )

        update: dict[str, Any] = {
            "messages": tool_messages,
            "turn_findings": turn_findings + new_findings,
            "findings": new_findings,
            "sources": new_sources,
            "turn_tools_used": turn_tools_used,
            "turn_errors": turn_errors + new_errors,
            "trace": trace,
        }
        if new_errors:
            update["error_log"] = new_errors
        return update

    # -----------------------------------------------------------------------
    # NODE 4: EVALUATOR (Reflection, Error Recovery & Loop Control)
    # -----------------------------------------------------------------------
    def evaluator_node(state: AgentState) -> dict[str, Any]:
        iteration = int(state.get("iteration", 1))
        max_iterations = int(state.get("max_iterations") or max_iter_default)
        query = state.get("current_query", "")
        turn_findings = state.get("turn_findings", [])
        turn_errors = state.get("turn_errors", [])
        used_tools = state.get("turn_tools_used", [])
        trace = list(state.get("trace", []))

        # Hard loop cap guarantees termination
        if iteration >= max_iterations:
            status: Literal[
                "sufficient", "needs_more", "fallback", "max_reached", "skipped"
            ] = "sufficient" if turn_findings else "max_reached"
            notes = (
                f"Reached max research iterations ({max_iterations}); "
                f"proceeding to synthesis with {len(turn_findings)} finding(s)."
            )
            trace.append(
                {"node": "evaluator", "summary": f"Decision -> responder ({status}) | {notes}"}
            )
            return {
                "evaluation_status": status,
                "evaluation_notes": notes,
                "refined_query": "",
                "trace": trace,
            }

        # Deterministic recovery: a tool failed and we have 0 findings yet -> fallback pass!
        if turn_errors and not turn_findings and "search_knowledge_base" not in used_tools:
            cleaned = _strip_urls(query) or "error handling LangGraph"
            notes = (
                f"Primary tool failed ({turn_errors[-1].get('error_type')}); "
                "looping back to researcher for fallback knowledge base / search pass."
            )
            trace.append(
                {"node": "evaluator", "summary": f"Decision -> researcher (fallback) | {notes}"}
            )
            return {
                "evaluation_status": "fallback",
                "evaluation_notes": notes,
                "refined_query": cleaned,
                "trace": trace,
            }

        # Live LLM reflection when we still have budget for another loop
        if llm is not None and turn_findings:
            try:
                structured_eval = llm.with_structured_output(ResearchEvaluation)
                snippet_summary = "\n".join(
                    f"- [{f['tool']}] {f['title']}: {f['snippet'][:220]}"
                    for f in turn_findings[:5]
                )
                result: ResearchEvaluation = structured_eval.invoke(
                    [
                        SystemMessage(
                            content=(
                                "You are the Evaluator node of a Research Assistant Agent. "
                                "Judge whether the retrieved findings are sufficient to write "
                                "a cited answer, or if one more research pass is genuinely needed."
                            )
                        ),
                        HumanMessage(
                            content=(
                                f"User query: {query}\n"
                                f"Pass: {iteration}/{max_iterations}\n"
                                f"Tools used: {used_tools}\n"
                                f"Errors: {turn_errors}\n"
                                f"Findings:\n{snippet_summary}"
                            )
                        ),
                    ]
                )
                if result.sufficient or result.next_action == "respond":
                    status = "sufficient"
                    route = "responder"
                elif result.next_action == "fallback":
                    status = "fallback"
                    route = "researcher"
                else:
                    status = "needs_more"
                    route = "researcher"

                trace.append(
                    {
                        "node": "evaluator",
                        "summary": f"Decision -> {route} ({status}) | {result.notes}",
                    }
                )
                return {
                    "evaluation_status": status,
                    "evaluation_notes": result.notes,
                    "refined_query": result.refined_query,
                    "trace": trace,
                }
            except Exception:
                # Fall through cleanly to deterministic evaluation
                pass

        # Deterministic coverage check
        if turn_findings:
            notes = (
                f"Collected {len(turn_findings)} grounded finding(s) across "
                f"{len(used_tools)} tool(s); ready for cited synthesis."
            )
            trace.append(
                {"node": "evaluator", "summary": f"Decision -> responder (sufficient) | {notes}"}
            )
            return {
                "evaluation_status": "sufficient",
                "evaluation_notes": notes,
                "refined_query": "",
                "trace": trace,
            }

        # Zero findings & another untried tool exists -> loop back once
        if "search_knowledge_base" not in used_tools or "web_search" not in used_tools:
            cleaned = _strip_urls(query)
            notes = "No findings retrieved on pass 1; retrying with alternative research tool."
            trace.append(
                {"node": "evaluator", "summary": f"Decision -> researcher (needs_more) | {notes}"}
            )
            return {
                "evaluation_status": "needs_more",
                "evaluation_notes": notes,
                "refined_query": cleaned,
                "trace": trace,
            }

        notes = "All available tools tried with no hits; proceeding to transparent response."
        trace.append(
            {"node": "evaluator", "summary": f"Decision -> responder (sufficient) | {notes}"}
        )
        return {
            "evaluation_status": "sufficient",
            "evaluation_notes": notes,
            "refined_query": "",
            "trace": trace,
        }

    # -----------------------------------------------------------------------
    # NODE 5: RESPONDER (Grounded Cited Synthesis)
    # -----------------------------------------------------------------------
    def responder_node(state: AgentState) -> dict[str, Any]:
        query = state.get("current_query", "")
        needs_research = state.get("needs_research", True)
        turn_findings = state.get("turn_findings", [])
        all_findings = state.get("findings", [])
        all_sources = state.get("sources", [])
        turn_errors = list(state.get("turn_errors", []))
        trace = list(state.get("trace", []))

        # Case 1: Empty prompt
        if not query or len(query.strip()) < 2:
            answer = (
                "Please enter a research topic, question, or URL so I can investigate it "
                "and return a cited summary (for example: *\"How does LangGraph handle "
                "state persistence and tool errors?\"*)."
            )
            trace.append({"node": "responder", "summary": "Returned polite input prompt."})
            return {
                "messages": [AIMessage(content=answer)],
                "final_answer": answer,
                "trace": trace,
            }

        # Map canonical location -> stable 1-based source ID
        source_id_by_loc = {
            str(s.get("location", "")).strip().lower(): s["id"]
            for s in all_sources
            if s.get("location")
        }

        active_findings = turn_findings if turn_findings else all_findings[-5:]
        used_source_ids: list[int] = []
        evidence_blocks: list[str] = []

        for finding in active_findings:
            loc_key = str(finding.get("location", "")).strip().lower()
            sid = source_id_by_loc.get(loc_key)
            if sid and sid not in used_source_ids:
                used_source_ids.append(sid)
            tag = f"[{sid}]" if sid else "[unnumbered]"
            evidence_blocks.append(
                f"{tag} {finding.get('title', 'Source')} ({finding.get('tool', 'tool')} — "
                f"{finding.get('location', '')}):\n{finding.get('snippet', '')}"
            )

        # Keep ordered list of cited sources for the bibliography
        sources_by_id = {s["id"]: s for s in all_sources}
        cited_sources = [sources_by_id[sid] for sid in used_source_ids if sid in sources_by_id]

        answer: str | None = None
        new_errors: list[dict[str, Any]] = []

        # Live LLM synthesis
        if llm is not None:
            try:
                history_text = _format_recent_history(state.get("messages", [])[:-1], limit=6)
                evidence_text = "\n\n".join(evidence_blocks) if evidence_blocks else "(No tool findings retrieved.)"
                error_text = (
                    "\n".join(
                        f"- {e.get('tool')}: {e.get('message')}" for e in turn_errors
                    )
                    if turn_errors
                    else "(None)"
                )
                synth_messages = [
                    SystemMessage(
                        content=(
                            "You are the Responder node of a LangGraph Research Assistant. "
                            "Write a clear, structured, accurate markdown response.\n"
                            "Strict citation rules:\n"
                            "1. Cite facts inline using ONLY the bracketed numeric IDs present "
                            "in the provided evidence (e.g., [1], [2]). NEVER invent URLs or sources.\n"
                            "2. If this is a follow-up question answered from conversation memory, "
                            "build cleanly on previous turns and cite the persisted source IDs.\n"
                            "3. If any tool errors occurred, briefly acknowledge the issue and note "
                            "how fallback evidence was used (or state clearly if no sources matched).\n"
                            "4. Do NOT include a 'Sources' section at the end — the application "
                            "appends the verified Sources table automatically."
                        )
                    ),
                    HumanMessage(
                        content=(
                            f"Conversation history:\n{history_text}\n\n"
                            f"Current user query: {query}\n"
                            f"Used fresh tool research this turn: {needs_research}\n\n"
                            f"Verified evidence:\n{evidence_text}\n\n"
                            f"Handled errors this turn:\n{error_text}"
                        )
                    ),
                ]
                llm_resp = llm.invoke(synth_messages)
                raw_text = _content_to_text(llm_resp.content)
                if raw_text:
                    answer = raw_text
            except Exception as exc:
                new_errors.append(
                    {
                        "node": "responder",
                        "tool": f"llm:{provider_info.provider}",
                        "error_type": type(exc).__name__,
                        "message": (
                            f"Responder LLM call failed ({type(exc).__name__}); "
                            "fell back to grounded deterministic synthesis."
                        ),
                    }
                )

        # Deterministic grounded synthesis (demo mode or LLM runtime fallback)
        if answer is None:
            answer = _deterministic_synthesis(
                query=query,
                needs_research=needs_research,
                active_findings=active_findings,
                source_id_by_loc=source_id_by_loc,
                turn_errors=turn_errors + new_errors,
            )

        # Append verified Sources footer automatically so citations are 100% authentic
        if cited_sources and "### Sources" not in answer:
            src_lines = ["\n\n### Sources"]
            for s in cited_sources:
                loc = str(s["location"])
                loc_md = f"[{loc}]({loc})" if loc.startswith(("http://", "https://")) else f"`{loc}`"
                src_lines.append(
                    f"- **[{s['id']}]** {s['title']} (`{s['tool']}`) — {loc_md}"
                )
            answer = answer.rstrip() + "\n" + "\n".join(src_lines)

        trace.append(
            {
                "node": "responder",
                "summary": (
                    f"Synthesized response with {len(cited_sources)} verified source(s)"
                    + (" (with error recovery note)" if (turn_errors or new_errors) else "")
                ),
            }
        )

        update: dict[str, Any] = {
            "messages": [AIMessage(content=answer)],
            "final_answer": answer,
            "trace": trace,
        }
        if new_errors:
            update["turn_errors"] = turn_errors + new_errors
            update["error_log"] = new_errors
        return update

    return {
        "planner": planner_node,
        "researcher": researcher_node,
        "tool_executor": tool_executor_node,
        "evaluator": evaluator_node,
        "responder": responder_node,
    }


def _deterministic_synthesis(
    query: str,
    needs_research: bool,
    active_findings: list[dict[str, Any]],
    source_id_by_loc: dict[str, int],
    turn_errors: list[dict[str, Any]],
) -> str:
    """Build a readable, strictly cited summary when running in demo/fallback mode."""
    lowered = query.lower().strip(" ?!.")
    if lowered in GREETING_PATTERNS and not active_findings:
        return (
            "Hello! I'm your **LangGraph Research Assistant**. Ask me any research "
            "question—or share a URL to inspect—and I'll plan sub-queries, run tools "
            "(`search_knowledge_base`, `web_search`, `fetch_webpage`), evaluate coverage, "
            "and respond with verified citations."
        )

    lines: list[str] = []

    if not needs_research and active_findings:
        lines.append(
            f"**Follow-up Recap (from persisted session memory)** for: *{query}*\n"
        )
        lines.append(
            "Using the research state already retained in this thread (no redundant tool "
            "calls needed), here are the key points:\n"
        )
    elif active_findings:
        lines.append(f"**Research Findings for:** *{query}*\n")
    else:
        lines.append(f"**No Verified Sources Matched:** *{query}*\n")
        lines.append(
            "I could not retrieve grounded sources for this request. Try rephrasing with "
            "broader technical keywords or providing an accessible `https://` URL."
        )

    # Deduplicate findings by location and summarize concisely with inline citations
    seen: set[str] = set()
    for finding in active_findings:
        loc_key = str(finding.get("location", "")).strip().lower()
        if loc_key in seen:
            continue
        seen.add(loc_key)
        sid = source_id_by_loc.get(loc_key)
        cite = f" [{sid}]" if sid else ""
        snippet = re.sub(r"\s+", " ", str(finding.get("snippet", ""))).strip()
        # Keep first ~2 sentences cleanly
        short = snippet[:320].rsplit(" ", 1)[0] + ("..." if len(snippet) > 320 else "")
        lines.append(f"- **{finding.get('title', 'Finding')}**{cite}: {short}")

    if turn_errors:
        lines.append("\n> **Handled Error & Recovery Notice:**")
        for err in turn_errors:
            lines.append(
                f"> - `{err.get('tool', 'system')}` ({err.get('error_type', 'error')}): "
                f"{err.get('message', '')}"
            )
        if active_findings:
            lines.append(
                "> - Recovered cleanly using alternative verified sources above."
            )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Conditional Edge Routers
# ---------------------------------------------------------------------------
def route_after_planner(state: AgentState) -> Literal["researcher", "responder"]:
    """Route to researcher when tools are required, or straight to responder for follow-ups."""
    return "researcher" if state.get("needs_research", True) else "responder"


def route_after_evaluator(state: AgentState) -> Literal["researcher", "responder"]:
    """Loop back to researcher on gaps/fallback within max_iterations, else synthesize."""
    status = state.get("evaluation_status", "sufficient")
    iteration = int(state.get("iteration", 1))
    max_iterations = int(state.get("max_iterations", 2))

    if status in {"needs_more", "fallback"} and iteration < max_iterations:
        return "researcher"
    return "responder"
