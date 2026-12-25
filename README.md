# LangGraph Research Assistant Agent

A stateful, multi-turn **Research Assistant AI Agent** built with **Python** and **LangGraph**, featuring a 5-node cyclic workflow (`planner → researcher → tool_executor → evaluator → responder`), structured tool calling across **3 tools**, **SQLite state persistence** across restarts, verifiable numeric citations, and graceful error recovery.

Built by **Muhammad Faris Bin Ghazali** (Computer Science, UMPSA) for the **SuDu AI — AI Engineer Intern Pre-Interview Task**.

---

## Key Capabilities

- **5-Node Cyclic LangGraph Architecture with 2 Conditional Routers**:
  - `planner` → Decides whether fresh tool research is needed or if a follow-up question can be answered directly from persisted conversation memory (`planner → responder` bypass).
  - `researcher` → Invokes structured function calling (`bind_tools`) across local knowledge base, live web search, and webpage fetch tools.
  - `tool_executor` → Executes tools in isolation, normalizes findings/sources, and catches all network/HTTP/validation errors into structured `error_log` entries without crashing.
  - `evaluator` → Audits evidence coverage against the plan; triggers a bounded recovery/fallback loop (`evaluator → researcher`) if a primary tool fails or evidence is incomplete, capped by `max_iterations`.
  - `responder` → Synthesizes a grounded Markdown response with inline citations (`[1]`, `[2]`) and an automatically verified **Sources** bibliography.
- **3 Integrated Tools** (`src/agent/tools.py`):
  1. `search_knowledge_base` — Weighted TF-IDF lexical retrieval over curated local Markdown docs (`knowledge_base/*.md`) with section-level citations.
  2. `web_search` — Live DuckDuckGo web search (`ddgs`) with timeout protection and graceful rate-limit/offline fallback.
  3. `fetch_webpage` — Live URL content extractor (`httpx` + `BeautifulSoup`) with strict URL validation and HTTP/timeout error envelopes.
- **Persistent Multi-Turn State (`SqliteSaver`)**:
  - Conversation messages (`add_messages`), accumulated findings, error logs, and deduplicated citation indices (`merge_sources` custom reducer) persist automatically in `data/checkpoints.db` keyed by `thread_id`—surviving CLI exits and browser refreshes.
- **Multi-Provider LLM Support + Zero-Key Demo Mode**:
  - Supports **Google Gemini** (`GEMINI_API_KEY`, free tier via Google AI Studio), **OpenAI** (`OPENAI_API_KEY`), and **Groq** (`GROQ_API_KEY`).
  - Automatically falls back to a **zero-API-key deterministic demo mode** (`--demo` or when no key is set) that runs the exact same 5-node LangGraph graph, real tool execution, SQLite checkpointing, and error-recovery loops out of the box.
- **Two Interfaces**:
  - **Rich Interactive CLI** (`python main.py`)
  - **Streamlit Web UI** (`streamlit run app.py`) with live node execution trace, persisted source inspector, handled errors log, SQLite thread switcher, and one-click demo scenarios.

---

## Architecture Diagram

```mermaid
flowchart TD
    START([START]) --> planner["1. planner\n(Analyze query, check memory,\nbuild sub-queries)"]
    planner -->|"needs_research = True"| researcher["2. researcher\n(Select tools via bind_tools\n& pass iteration state)"]
    planner -->|"needs_research = False\n(direct follow-up / empty input)"| responder["5. responder\n(Synthesize grounded answer\nwith [1], [2] citations)"]
    researcher --> tool_executor["3. tool_executor\n(Run search_knowledge_base,\nweb_search, fetch_webpage;\ncatch errors gracefully)"]
    tool_executor --> evaluator["4. evaluator\n(Check evidence coverage,\nerror fallback & max_iterations)"]
    evaluator -->|"fallback / needs_more\nAND iteration < max_iterations"| researcher
    evaluator -->|"sufficient OR\niteration >= max_iterations"| responder
    responder --> END([END])

    subgraph Persistence["SQLite Checkpointer (SqliteSaver)"]
        DB[(data/checkpoints.db\nthread_id -> messages, findings,\ndeduplicated sources, error_log)]
    end
    planner -. checkpoint .-> DB
    responder -. checkpoint .-> DB
```

---

## Quick Start

### 1. Clone and Create a Virtual Environment

```bash
git clone https://github.com/Redphantom360/langgraph-research-assistant.git
cd langgraph-research-assistant
python -m venv .venv
```

Activate the virtual environment:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure an LLM API Key (Optional)

Copy `.env.example` to `.env` and add **any one** API key (Google Gemini offers a free tier via [Google AI Studio](https://aistudio.google.com/)):

```bash
cp .env.example .env
```

```env
LLM_PROVIDER=auto
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

> **No API key?** You can skip `.env` completely—the agent automatically runs in zero-key demo mode while still executing the real LangGraph workflow, real tools, SQLite checkpoints, and error-recovery loops.

---

## Running the Agent

### Option A: Streamlit Web UI (Recommended for Visual Exploration & Demo)

```bash
streamlit run app.py
```

Open the local URL shown in your terminal. Use the sidebar to switch SQLite session threads, trigger the 3 one-click demo scenarios, and inspect the live execution trace, persisted sources, and handled error log.

### Option B: Interactive Rich CLI

```bash
# Interactive multi-turn session persisted under thread 'research-1'
python main.py --thread research-1

# Force offline/zero-key demo mode
python main.py --demo --thread demo-1

# Single-shot query
python main.py --thread research-1 --query "How does LangGraph handle checkpointing?"

# Print the compiled LangGraph Mermaid diagram
python main.py --graph
```

**CLI Commands:** `/sources`, `/trace`, `/threads`, `/thread <id>`, `/graph`, `/exit`

### Option C: Automated 3-Turn End-to-End Demo Script

```bash
python demo_script.py
```

This runs 3 consecutive scenarios automatically:
1. **Turn 1:** Multi-step research invoking multiple tools (`search_knowledge_base` + `web_search`) with numbered citations.
2. **Simulated Process Restart → Turn 2:** Closes the first agent instance, loads a fresh instance from the same SQLite database + `thread_id`, and answers a follow-up question directly via `planner → responder` from persisted memory.
3. **Turn 3:** Fetches an intentionally unreachable URL (`https://nonexistent.invalid/report`), catches the network failure cleanly, triggers the `evaluator → researcher` fallback loop, and recovers with grounded citations.

---

## Running Tests

```bash
pytest -v
```

The 9-test suite (`tests/test_agent.py`) verifies:
- 5-node LangGraph topology & Mermaid export
- Local knowledge base ranked retrieval & citations
- Invalid/unreachable URL graceful error handling
- Multi-tool research turn & verified `### Sources` output
- True SQLite persistence across separate agent instances + `planner → responder` follow-up routing
- Broken URL triggering the `evaluator → researcher` fallback recovery loop
- Empty input validation
- Cross-turn source deduplication with stable `[1]`, `[2]` IDs
- Hard `max_iterations` loop guard preventing infinite cycles

---

## Project Structure

```text
langgraph-research-assistant/
├── app.py                              # Streamlit Web UI with live state & trace inspector
├── main.py                             # Interactive Rich CLI
├── demo_script.py                      # 3-turn automated demo (multi-tool, restart persistence, error recovery)
├── requirements.txt                    # Python dependencies
├── .env.example                        # Environment template (Gemini, OpenAI, Groq, demo)
├── README.md                           # Setup & usage documentation
├── WRITEUP.md                          # 1–2 page architecture & design write-up
├── DEMO_GUIDE.md                       # Step-by-step guide for recording the demo video
├── docs/
│   └── Architecture_Writeup.pdf        # Formatted 2-page PDF version of the write-up
├── knowledge_base/                     # Curated local research corpus for document retrieval
│   ├── langgraph_agent_patterns.md
│   ├── enterprise_erp_wms_mes_ai.md
│   ├── rag_and_grounded_citations.md
│   └── llm_tool_calling_reliability.md
├── src/
│   └── agent/
│       ├── state.py                    # Typed AgentState, Pydantic outputs, merge_sources reducer
│       ├── tools.py                    # search_knowledge_base, web_search, fetch_webpage
│       ├── llm.py                      # Multi-provider LLM factory + auto-detection
│       ├── nodes.py                    # 5 graph nodes + 2 conditional edge routers
│       └── graph.py                    # StateGraph compilation + SqliteSaver runner
└── tests/
    └── test_agent.py                   # 9 automated pytest tests
```

---

## Architecture Write-Up

See [`WRITEUP.md`](WRITEUP.md) (or the formatted 2-page PDF in [`docs/Architecture_Writeup.pdf`](docs/Architecture_Writeup.pdf)) for the architecture diagram, design decisions & trade-offs, future improvements, and key engineering challenge solved.
