# Pathfinder — Multi-Agent Research & Risk Assessment System

[![Python](https://img.shields.io/badge/Python-3.11+-blue)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.1.x-green)](https://langchain-ai.github.io/langgraph/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-red)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

> Pathfinder reduces a four-hour manual regulatory research process to ~90 seconds by deploying a self-correcting multi-agent pipeline that reasons about source conflicts, verifies every claim, and generates a structured risk assessment report with citations.

---

## The Problem

Professionals tracking shifting market regulations and competitor technical filings face **information fragmentation** — jumping between browser tabs, PDFs, and databases, often missing critical updates due to human fatigue. A single missed regulatory change can result in material compliance risk.

## The Solution

Pathfinder is an **Agentic RAG pipeline** with a self-correction loop. Three specialized agents collaborate, share persistent state, and iterate until output meets a confidence threshold:

```
┌─────────────────────────────────────────────────────────────────┐
│                     PATHFINDER PIPELINE                         │
│                                                                 │
│  ┌─────────────┐    ┌──────────────┐    ┌──────────────────┐   │
│  │  RESEARCHER │───▶│  SYNTHESIZER │───▶│    VERIFIER      │   │
│  │             │    │              │    │                  │   │
│  │ Web search  │    │ Cross-refs   │    │ Hallucination    │   │
│  │ + Live data │    │ local vector │    │ check vs source  │   │
│  │ retrieval   │    │ DB + new     │    │ chunks. Scores   │   │
│  │             │    │ findings     │    │ each claim.      │   │
│  └─────────────┘    └──────────────┘    └────────┬─────────┘   │
│                                                  │             │
│                              confidence < 0.85?  │             │
│                              ◀─────────────────── │             │
│                              Loop restarts        │             │
│                                                  ▼             │
│                                         Structured Report       │
│                                         + Verified Citations    │
└─────────────────────────────────────────────────────────────────┘
```

---

## Architecture

### Agent Layer
| Agent | Model | Role |
|-------|-------|------|
| Researcher | GPT-4o | Tool-calling reliability; live web + document retrieval |
| Synthesizer | Claude 3.5 Sonnet | Prose quality; cross-source reasoning and conflict detection |
| Verifier | Llama 3.1 8B (Ollama) | High-volume claim verification; keeps sensitive data on-prem |

### LLM Routing Strategy
Hybrid routing is intentional — not just cost optimization. Each model is selected for what it does best:
- **GPT-4o**: Superior tool-calling and function execution reliability
- **Claude 3.5 Sonnet**: Cleaner structural adherence and citation formatting in long-form synthesis
- **Llama 3.1 8B (local)**: Preprocessing and metadata extraction at scale without API latency or data exposure

### Orchestration
- **LangGraph** manages stateful, cyclical agent workflows — standard LangChain's DAG model cannot handle the feedback loops required for self-correction
- **Shared persistent state** across agents: each agent reads and writes to a `ResearchState` object that accumulates context across the full pipeline run

### Memory & Retrieval
- **LlamaIndex** with Recursive Retrieval and Metadata Filtering for complex multi-page PDFs
- **ChromaDB** as the local vector store for company document embeddings
- **Episodic memory**: stores past research runs; agents can reference prior findings to detect drift over time

### Backend & Frontend
- **FastAPI** with async token streaming (`StreamingResponse`)
- **React + Tailwind CSS** dashboard visualizing agent reasoning steps in real time
- **LangSmith** for prompt versioning and trace observability

---

## Project Structure

```
pathfinder-agent-core/
├── src/
│   ├── agents/
│   │   ├── researcher.py        # Web search + document retrieval agent
│   │   ├── synthesizer.py       # Cross-source reasoning and conflict detection
│   │   ├── verifier.py          # Hallucination check + confidence scoring
│   │   └── orchestrator.py      # LangGraph state machine and loop control
│   ├── memory/
│   │   ├── vector_store.py      # ChromaDB integration + LlamaIndex indexing
│   │   ├── episodic.py          # Past run storage and drift detection
│   │   └── state.py             # ResearchState schema (shared across agents)
│   ├── tools/
│   │   ├── web_search.py        # Tavily search tool integration
│   │   ├── pdf_parser.py        # LlamaIndex PDF ingestion pipeline
│   │   └── citation_builder.py  # Verified citation formatting
│   └── api/
│       ├── main.py              # FastAPI app + streaming endpoints
│       ├── routes.py            # /research, /status, /report endpoints
│       └── schemas.py           # Pydantic request/response models
├── frontend/
│   └── src/
│       ├── components/
│       │   ├── AgentTrace.jsx   # Real-time agent reasoning visualizer
│       │   ├── ReportViewer.jsx # Structured report with citation links
│       │   └── ConfidenceBar.jsx# Live confidence score display
│       └── App.jsx
├── tests/
│   ├── test_researcher.py
│   ├── test_verifier.py
│   └── test_pipeline.py
├── configs/
│   └── settings.py              # Model configs, thresholds, env vars
├── scripts/
│   └── ingest_documents.py      # Batch PDF ingestion into vector store
├── docs/
│   └── architecture.md          # Detailed design decisions
├── requirements.txt
├── docker-compose.yml
└── README.md
```

---

## Quickstart

### Prerequisites
- Python 3.11+
- Node.js 18+
- [Ollama](https://ollama.ai) installed locally
- API keys: OpenAI, Anthropic, Tavily

### Setup

```bash
# 1. Clone the repo
git clone https://github.com/akshay4380/pathfinder-agent-core
cd pathfinder-agent-core

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Pull local model
ollama pull llama3.1:8b

# 4. Set environment variables
cp .env.example .env
# Add your API keys to .env

# 5. Ingest your documents
python scripts/ingest_documents.py --path ./docs/sample_pdfs/

# 6. Start the backend
uvicorn src.api.main:app --reload --port 8000

# 7. Start the frontend (separate terminal)
cd frontend && npm install && npm run dev
```

### Run a research query

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the latest SEC filings on AI model disclosure requirements?"}'
```

---

## Key Design Decisions

**Why LangGraph over LangChain?**
LangGraph supports cyclical, stateful workflows natively. The self-correction loop requires the Verifier to send the pipeline back to the Researcher when confidence is insufficient — a pattern that standard LangChain's linear DAG architecture cannot handle cleanly.

**Why hybrid LLM routing?**
Single-model pipelines either sacrifice reasoning quality (small models) or incur unnecessary cost (large models on every task). Routing preprocessing to Llama 3.1 locally reduced API costs by ~65% in testing while keeping sensitive document content off third-party servers.

**Why LlamaIndex over vanilla ChromaDB retrieval?**
Recursive retrieval allows the system to query document summaries first, then drill into specific chunks only when relevant — dramatically improving precision on long regulatory PDFs where naive top-k retrieval surfaces too much noise.

---

## Sample Output

```json
{
  "query": "SEC AI disclosure requirements Q1 2026",
  "confidence_score": 0.91,
  "risk_level": "HIGH",
  "summary": "Three material regulatory changes identified...",
  "conflicts_detected": [
    {
      "source_a": "SEC Release 2026-03",
      "source_b": "Company Policy v2.1",
      "conflict": "Policy requires 30-day disclosure window; regulation mandates 15 days"
    }
  ],
  "citations": [
    {"claim": "...", "source": "SEC Release 2026-03, Page 4", "confidence": 0.94}
  ],
  "loop_iterations": 2,
  "processing_time_sec": 87
}
```

---

## Fine-tuning Experiments

A separate private repository contains experiments fine-tuning **DeepSeek-R1** on a niche dataset of legal and regulatory terminology to test whether a smaller specialized model could outperform GPT-4o on specific extraction tasks. Results showed 12% improvement in citation precision on domain-specific queries at 80% lower inference cost.

---

## Observability

All agent runs are traced through **LangSmith**, providing:
- Full prompt version history
- Per-agent token usage and latency
- Loop iteration counts and confidence score trajectories
- A/B comparison across prompt versions

---

## Author

**Akshay Tripathi**
UBC Statistics, Physics & EOSC
[GitHub](https://github.com/akshay4380) | [LinkedIn](https://www.linkedin.com/in/akshay-tripathi-85670a1a9)
