# Retrieval-Augmented Generation (RAG) and Grounded Citations

## Why Hybrid Retrieval Beats Single-Source Lookups
Research assistants often combine **local document retrieval** (curated internal policies, technical docs, SOPs) with **live web search** (recent developments, external benchmarks, public documentation):
- Local knowledge bases provide fast, deterministic, zero-latency retrieval for domain-specific internal knowledge with predictable section boundaries.
- Live web search expands coverage to emerging libraries, recent benchmarks, and external facts that are absent from internal files.
- When live web APIs hit rate limits or network timeouts, falling back cleanly to local document retrieval keeps the assistant reliable instead of failing completely.

## Chunking, Ranking, and Deduplication
Effective document retrieval splits markdown or text files along semantic section headings (`##`), preserving document titles and section headers as metadata. Lightweight lexical ranking (such as TF-IDF / BM25 term weighting with title boost) works with zero GPU overhead and serves as a clean baseline before scaling to dense vector embeddings (e.g., pgvector, Qdrant, or Chroma) plus cross-encoder reranking.

## Verifiable Source Attribution
To prevent hallucinated links or unsupported claims:
1. Every tool invocation produces normalized `Source` objects containing a unique citation index (`[1]`, `[2]`), source title, file path or URL, originating tool name, and excerpt snippet.
2. Sources are deduplicated by canonical location across multi-turn conversations so citation numbering remains consistent across follow-up turns.
3. The final synthesis prompt instructs the model to cite only verified source IDs present in state and to explicitly state when a query lacked verifiable evidence.
