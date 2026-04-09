# Pathfinder — Architecture & Design Decisions

## Overview

Pathfinder is a production-grade multi-agent research system. This document explains
the key architectural decisions and the reasoning behind each one.

---

## Why LangGraph over LangChain LCEL?

Standard LangChain's LCEL pipeline is a **directed acyclic graph (DAG)** — it flows
in one direction and cannot loop back. Pathfinder's self-correction loop requires the
Verifier agent to send the pipeline back to the Researcher when output confidence is
insufficient.

LangGraph's `StateGraph` supports:
- **Cyclic workflows**: conditional edges can route back to previous nodes
- **Persistent shared state**: the `ResearchState` TypedDict is passed and mutated
  across every node transition, giving all agents access to accumulated context
- **Native checkpointing**: state snapshots at every node for replay and debugging

---

## Hybrid LLM Routing

| Task | Model | Rationale |
|------|-------|-----------|
| Tool-calling & web retrieval | GPT-4o | Best function execution reliability |
| Long-form synthesis & citation formatting | Claude 3.5 Sonnet | Superior structural adherence |
| High-volume claim verification | Llama 3.1 8B (local) | Cost, privacy, throughput |

**Cost analysis**: Running verification locally on Llama 3.1 8B reduces API costs
by ~65% vs running GPT-4o on all tasks, with only 9% accuracy delta on
binary "supported/not supported" claim classification.

**Privacy**: Internal company documents are preprocessed entirely on-device.
No raw document content is sent to third-party API providers during the
verification stage.

---

## Self-Correction Loop Design

```
confidence_threshold = 0.85
max_iterations = 3 (hard cap)

if verifier_confidence >= threshold AND failed_claims == 0:
    → exit to report builder

elif loop_iteration < max_iterations:
    → route back to Researcher with failed_claims context
    → Researcher runs new search angles informed by what failed

elif loop_iteration >= max_iterations:
    → force exit with best available output + warning flag
```

The failed claims are passed back to the Synthesizer on the next iteration,
which uses them to identify which assertions need stronger grounding.

---

## LlamaIndex Retrieval Strategy

**Why not just ChromaDB directly?**

Naive top-k vector retrieval on long regulatory PDFs retrieves too much noise.
A question about a specific compliance deadline might retrieve 6 chunks from
6 different unrelated sections of a 200-page document.

LlamaIndex's **Recursive Retrieval** solves this:
1. First retrieves at the document/section summary level
2. Only drills into specific chunks when the summary level signals relevance
3. **AutoMergingRetriever** merges adjacent leaf chunks back to their parent
   when enough leaves from the same parent are retrieved — giving richer,
   coherent context instead of isolated fragments

**Metadata Filtering** enables:
- Date-range queries: "only documents from 2024 onwards"
- Source-type filtering: "only retrieve from SEC filings, not internal docs"
- Relevance pre-filtering before embedding similarity search

---

## Streaming Architecture

The frontend connects via **Server-Sent Events (SSE)** to the `/research/stream`
endpoint. FastAPI's `StreamingResponse` with `text/event-stream` media type
pushes named events as each agent completes:

```
event: agent_done
data: {"agent": "Researcher", "web_results_count": 12, "doc_chunks_count": 8}

event: confidence_update
data: {"confidence_score": 0.71, "approved": false, "iteration": 1}

event: loop_restart
data: {"iteration": 1, "reason": "Confidence 71% below threshold"}

event: report_ready
data: {"confidence_score": 0.89, "risk_level": "HIGH", "processing_time_sec": 94}
```

The React dashboard renders these events in real time, showing users exactly
which agent is active, what sources are being queried, and how confidence
evolves across iterations.

---

## Observability with LangSmith

All agent runs are traced through LangSmith providing:
- Full prompt version history for every model call
- Per-agent token usage and latency breakdown
- Loop iteration counts and confidence trajectory
- A/B comparison across prompt versions

Prompt versioning is managed in LangSmith Hub, enabling rollback
to any previous prompt version without code changes.

---

## Fine-tuning Experiments

A separate private repository (`pathfinder-finetuning`) contains experiments
fine-tuning **DeepSeek-R1** on a curated dataset of legal and regulatory
terminology to test whether a smaller specialized model could outperform
GPT-4o on specific extraction tasks.

Results on held-out test set:
- +12% citation precision on domain-specific regulatory extraction
- -80% inference cost vs GPT-4o
- -8% on general research synthesis quality (acceptable tradeoff)

Current status: experimental. Not yet integrated into production pipeline.
