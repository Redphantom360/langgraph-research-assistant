# Reliable LLM Tool Calling and Graceful Error Handling

## Common Failure Modes in Agentic Tool Execution
Agents interacting with external tools encounter predictable real-world failures:
- **Network & HTTP Errors**: DNS failures, connection timeouts, HTTP 403/404/500 responses, or malformed URLs supplied by users.
- **Rate Limits and Quotas**: Search providers (e.g., DuckDuckGo) or LLM APIs returning HTTP 429 throttling responses under burst traffic.
- **Malformed Tool Arguments**: Models occasionally emit empty queries, invalid URL schemes, or unsupported parameters.
- **Infinite Retry Loops**: An agent repeatedly invoking a broken tool without tracking iteration counts can exhaust token budgets and hang indefinitely.

## Defensive Engineering Patterns
1. **Strict Schema Validation**: Define tool inputs with Pydantic schemas (`args_schema`) and validate URL schemes (`http`/`https`) and query length before executing external requests.
2. **Structured Error Envelopes**: Never let raw exceptions crash the LangGraph execution loop. Catch tool failures inside the execution node, return a structured JSON error payload (`{"status": "error", "error_type": ..., "message": ...}`) as a `ToolMessage`, and append an audit entry to `state["error_log"]`.
3. **Evaluator-Driven Recovery**: After a tool fails, an Evaluator node decides whether an alternative tool (such as local knowledge base retrieval) can still answer the query or whether to proceed directly to synthesis with a transparent explanation of what failed.
4. **Bounded Execution (`max_iterations`)**: Always enforce an explicit iteration counter and LangGraph `recursion_limit` so cyclic graphs are guaranteed to converge and return a helpful response.
