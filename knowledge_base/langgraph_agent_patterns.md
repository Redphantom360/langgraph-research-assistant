# LangGraph Agent Architecture Patterns

## Core Graph Primitives
LangGraph models agentic workflows as stateful directed graphs (including controlled cycles) built from three core primitives:
- **State (`TypedDict` or Pydantic schema)**: A shared, strongly typed memory object passed between nodes. Reducers such as `Annotated[list, add_messages]` or `operator.add` allow nodes to append messages, findings, and errors safely without overwriting previous history.
- **Nodes**: Pure Python functions or runnables that inspect current state, execute a focused responsibility (planning, tool selection, tool execution, evaluation, or synthesis), and return partial state updates.
- **Edges and Conditional Routing**: Deterministic edges connect sequential stages, while conditional edges inspect updated state to branch dynamically—such as skipping unnecessary web lookups for conversational follow-ups or looping back for additional tool calls when initial evidence is incomplete.

## Planner-Researcher-Evaluator-Responder Loop
Production research agents outperform naive single-prompt ReAct loops when responsibilities are explicitly separated:
1. **Planner Node**: Decomposes a user prompt into targeted sub-questions, checks prior conversation turns to decide whether fresh tool calls are even necessary, and selects suitable tools.
2. **Researcher Node**: Uses structured function calling (`bind_tools`) to invoke specific tools with validated arguments.
3. **Tool Execution Node**: Runs each tool in isolation, captures structured source metadata, and converts exceptions (timeouts, HTTP errors, invalid URLs) into structured error observations rather than crashing the graph.
4. **Evaluator Node**: Audits collected evidence against the plan. If gaps remain—or if a primary tool failed and a fallback source is available—it routes back to the Researcher node while enforcing a hard `max_iterations` guard to guarantee termination.
5. **Responder Node**: Synthesizes an answer grounded strictly in retrieved findings and conversation memory, embedding inline numeric citations (`[1]`, `[2]`) linked to verified sources.

## State Persistence and Checkpointing
Checkpointers such as `SqliteSaver` or `PostgresSaver` serialize graph state snapshots after every super-step keyed by `thread_id`. This enables:
- Multi-turn conversational continuity across separate CLI runs, HTTP requests, or browser refreshes.
- Time-travel debugging and replay of intermediate node transitions.
- Fault-tolerant resumption if an external API temporarily fails mid-workflow.
