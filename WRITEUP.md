# Architecture & Design Write-Up: LangGraph Research Assistant Agent

**Author:** Muhammad Faris Bin Ghazali (B.Comp.Sc. (Hons.), UMPSA)  
**Target Role:** AI Engineer Intern — SuDu AI  
**Date:** December 2026

---

## 1. System Architecture

The Research Assistant is implemented as a **5-node cyclic state machine** in **LangGraph** backed by a persistent **SQLite checkpointer** (`SqliteSaver`). Rather than letting a single prompt loop blindly over tools, responsibilities are explicitly decomposed into planning, tool selection, isolated tool execution, reflection/recovery, and cited synthesis.

```mermaid
flowchart TD
    START([START]) --> planner["1. planner\n- Validate input\n- Read SQLite memory\n- Plan sub-queries & tools"]
    planner -->|"needs_research = True"| researcher["2. researcher\n- LLM bind_tools / dispatch\n- Increment iteration"]
    planner -->|"needs_research = False\n(follow-up or empty input)"| responder["5. responder\n- Grounded synthesis\n- Inline [1],[2] citations\n- Transparent error notes"]
    researcher --> tool_executor["3. tool_executor\n- search_knowledge_base\n- web_search (DuckDuckGo)\n- fetch_webpage (httpx+BS4)\n- Catch & log errors cleanly"]
    tool_executor --> evaluator["4. evaluator\n- Audit findings vs plan\n- Detect failed tools\n- Enforce max_iterations"]
    evaluator -->|"fallback / needs_more\nAND iteration < max_iterations"| researcher
    evaluator -->|"sufficient OR\niteration >= max_iterations"| responder
    responder --> END([END])
```

### Shared State & Persistence (`src/agent/state.py`)
`AgentState` separates **persistent cross-turn memory** from **per-turn working memory**:
- **Persisted via reducers in SQLite (`data/checkpoints.db`)**: `messages` (`add_messages`), `findings` (`operator.add`), `error_log` (`operator.add`), and `sources` (custom `merge_sources` reducer).
- **Reset each turn by `planner`**: `iteration`, `turn_findings`, `turn_tools_used`, `turn_errors`, `evaluation_status`, and `trace` (powering the live CLI & Streamlit node timeline).

---

## 2. Key Design Decisions & Trade-Offs

| Decision | Chosen Approach | Trade-Off Considered |
|---|---|---|
| **Graph Topology** | Explicit 5-node Planner → Researcher → Tool Executor → Evaluator → Responder cycle with 2 conditional edges. | Adds slight latency vs. a 2-node ReAct loop, **but** makes routing deterministic, testable, observable per node, and allows skipping tools entirely on memory follow-ups (`planner → responder`). |
| **State Persistence** | Real SQLite checkpointing (`SqliteSaver`) keyed by `thread_id`. | Slightly more setup than `MemorySaver`, **but** survives process restarts and browser refreshes—matching real production agent workloads. |
| **Retrieval Strategy** | Hybrid: lightweight weighted TF-IDF over section-chunked local Markdown (`search_knowledge_base`) + live DuckDuckGo (`web_search`) + direct URL reader (`fetch_webpage`). | Lexical TF-IDF lacks deep semantic paraphrase recall compared to dense vector embeddings, **but** requires zero GPU/external vector DB setup, runs in milliseconds, and provides reliable offline fallback when live web search fails. |
| **Error Handling** | Isolated `tool_executor` node returning structured JSON error envelopes (`status: "error"`, `error_type`, `message`) + `evaluator` fallback loop. | Requires extra state fields (`turn_errors`, `error_log`), **but** guarantees malformed URLs, HTTP 404/timeouts, rate limits, or LLM API failures never crash the graph and are communicated transparently to the user. |
| **LLM Abstraction** | Multi-provider factory (Google Gemini default, OpenAI & Groq fallbacks) + zero-API-key deterministic demo fallback. | Maintaining fallback synthesis adds code, **but** guarantees reviewers can execute the full LangGraph graph, real tools, SQLite checkpoints, and automated `pytest` suite immediately even without paid API keys. |

---

## 3. One Challenge Faced & How I Solved It

### Challenge: Preventing Infinite Retry Cycles & Citation Drift Across Multi-Turn Checkpoints
When testing error scenarios—such as asking the agent to inspect an unreachable URL (`https://nonexistent.invalid/report`) or running when live web search is rate-limited—two subtle bugs surfaced:
1. **Unbounded Reflection Loops**: If the `evaluator` saw `0 findings` and routed blindly back to `researcher`, the agent could repeat the exact same failing `fetch_webpage` call indefinitely, burning tokens or hitting LangGraph's recursion limit with an unhandled crash.
2. **Duplicate Citation Numbering Across Turns**: Because `SqliteSaver` persists `sources` across Turn 1, Turn 2, and Turn 3, simply appending tool results with `operator.add` caused the same knowledge-base section to appear twice as `[1]` and `[4]`, breaking inline citation consistency on follow-up questions.

### Solution
1. **Stateful Recovery + Hard Loop Guards**: I added `turn_tools_used` and `turn_errors` to `AgentState` and fed them into both `evaluator` and `researcher`. When `fetch_webpage` fails on Pass 1, `evaluator` explicitly sets `evaluation_status = "fallback"`, strips the broken URL into a clean `refined_query`, and `researcher` selects an untried fallback tool (`search_knowledge_base`) on Pass 2. A hard `iteration < max_iterations` guard inside `route_after_evaluator` (backed by `recursion_limit=20`) guarantees termination even if every tool fails.
2. **Canonical Citation Deduplication (`merge_sources`)**: I wrote a custom LangGraph state reducer that deduplicates incoming sources by case-normalized canonical `location` (URL or `knowledge_base/file.md#section`) while assigning immutable 1-based IDs (`[1]`, `[2]`, …). Both behaviors are locked down by automated tests in `tests/test_agent.py`.

---

## 4. What I Would Improve With More Time

1. **Hybrid Dense + Lexical RAG (`pgvector` / Qdrant + Reranker)**: Upgrade `search_knowledge_base` to combine BM25 with dense embeddings and a cross-encoder reranker, plus support PDF/DOCX/CSV uploads directly in the Streamlit UI.
2. **Parallel Sub-Query Fan-Out (`LangGraph Send API`) & Token Streaming**: Execute multiple planned sub-queries concurrently across parallel `researcher` branches using `Send`, and stream live node events (`astream_events`) into the UI instead of waiting for full turn completion.
3. **Human-in-the-Loop Checkpoints (`interrupt()`)**: Add LangGraph `interrupt()` pause points so a user can edit the generated research plan (or approve external write actions in an ERP/WMS setting) before tools execute.
4. **Automated Evaluation & Observability**: Integrate LangSmith / Langfuse tracing and an automated evaluation harness measuring citation faithfulness, answer relevance, latency per node, and tool-recovery success rate across a 50-query benchmark set.
