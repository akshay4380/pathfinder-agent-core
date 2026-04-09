"""
main.py — FastAPI Application

Provides the backend API for Pathfinder with:
- POST /research — start a research pipeline run (streaming)
- GET /research/{session_id}/status — poll run status
- GET /research/{session_id}/report — retrieve final report
- POST /ingest — ingest new documents into the vector store
- GET /health — health check

Streaming is implemented via Server-Sent Events (SSE) using
FastAPI's StreamingResponse. The frontend React app connects
to the /research stream endpoint and renders agent reasoning
steps in real time as they are emitted.
"""

import uuid
import json
import logging
from datetime import datetime
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from src.api.schemas import (
    ResearchRequest,
    ResearchResponse,
    StatusResponse,
    IngestRequest,
)
from src.agents.orchestrator import PathfinderOrchestrator
from src.memory.vector_store import PathfinderVectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Pathfinder API",
    description="Multi-Agent Research & Risk Assessment System",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session store (use Redis in production)
active_sessions: dict = {}


# ── Health check ─────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


# ── Research endpoints ────────────────────────────────────────────────────────

@app.post("/research/stream")
async def research_stream(request: ResearchRequest):
    """
    Start a research pipeline run and stream agent events via SSE.
    
    The frontend connects to this endpoint and receives real-time
    updates as each agent completes its work. Events include:
    - agent_start: {agent_name, iteration}
    - agent_done: {agent_name, summary}
    - confidence_update: {score, approved}
    - loop_restart: {iteration, failed_claims_count}
    - report_ready: {report, citations, processing_time}
    """
    session_id = request.session_id or str(uuid.uuid4())
    orchestrator = PathfinderOrchestrator()

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            yield _sse_event("session_started", {
                "session_id": session_id,
                "query": request.query,
                "timestamp": datetime.utcnow().isoformat(),
            })

            async for event in orchestrator.stream(request.query, session_id):
                node_name = list(event.keys())[0] if event else None

                if node_name == "researcher":
                    state = event["researcher"]
                    yield _sse_event("agent_done", {
                        "agent": "Researcher",
                        "iteration": state.get("loop_iteration", 0),
                        "web_results_count": len(state.get("researcher_web_results", [])),
                        "doc_chunks_count": len(state.get("researcher_doc_chunks", [])),
                    })

                elif node_name == "synthesizer":
                    state = event["synthesizer"]
                    yield _sse_event("agent_done", {
                        "agent": "Synthesizer",
                        "risk_level": state.get("synthesizer_risk_level", "UNKNOWN"),
                        "conflicts_found": len(state.get("synthesizer_conflicts", [])),
                        "draft_length": len(state.get("synthesizer_draft", "")),
                    })

                elif node_name == "verifier":
                    state = event["verifier"]
                    confidence = state.get("verifier_confidence_score", 0)
                    approved = state.get("verifier_approved", False)
                    failed = state.get("verifier_failed_claims", [])

                    yield _sse_event("confidence_update", {
                        "agent": "Verifier",
                        "confidence_score": confidence,
                        "approved": approved,
                        "failed_claims_count": len(failed),
                        "iteration": state.get("loop_iteration", 0),
                    })

                    if not approved and state.get("loop_iteration", 0) < state.get("max_iterations", 3):
                        yield _sse_event("loop_restart", {
                            "iteration": state.get("loop_iteration", 0),
                            "reason": f"Confidence {confidence:.2%} below threshold. Restarting.",
                        })

                elif node_name == "report_builder":
                    state = event["report_builder"]
                    active_sessions[session_id] = state

                    yield _sse_event("report_ready", {
                        "session_id": session_id,
                        "confidence_score": state.get("verifier_confidence_score", 0),
                        "risk_level": state.get("synthesizer_risk_level", "UNKNOWN"),
                        "loop_iterations": state.get("loop_iteration", 0),
                        "processing_time_sec": state.get("processing_time_sec", 0),
                        "citations_count": len(state.get("final_citations", [])),
                        "report_preview": (state.get("final_report", "")[:300] + "..."),
                    })

            yield _sse_event("stream_complete", {"session_id": session_id})

        except Exception as e:
            logger.error(f"Stream error for session {session_id}: {e}")
            yield _sse_event("error", {"message": str(e), "session_id": session_id})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/research", response_model=ResearchResponse)
async def research_sync(request: ResearchRequest, background_tasks: BackgroundTasks):
    """
    Non-streaming research endpoint. Runs the full pipeline synchronously
    and returns the complete report. Use /research/stream for real-time UI.
    """
    session_id = request.session_id or str(uuid.uuid4())
    orchestrator = PathfinderOrchestrator()

    final_state = orchestrator.run(request.query, session_id)

    if final_state.get("error"):
        raise HTTPException(status_code=500, detail=final_state["error"])

    active_sessions[session_id] = final_state

    return ResearchResponse(
        session_id=session_id,
        query=request.query,
        report=final_state.get("final_report", ""),
        risk_level=final_state.get("synthesizer_risk_level", "UNKNOWN"),
        confidence_score=final_state.get("verifier_confidence_score", 0),
        loop_iterations=final_state.get("loop_iteration", 0),
        processing_time_sec=final_state.get("processing_time_sec", 0),
        citations=final_state.get("final_citations", []),
        conflicts=final_state.get("synthesizer_conflicts", []),
    )


@app.get("/research/{session_id}/report")
async def get_report(session_id: str):
    """Retrieve the final report for a completed session."""
    if session_id not in active_sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    state = active_sessions[session_id]
    return {
        "session_id": session_id,
        "report": state.get("final_report"),
        "citations": state.get("final_citations", []),
        "confidence_score": state.get("verifier_confidence_score", 0),
        "risk_level": state.get("synthesizer_risk_level"),
    }


# ── Document ingestion ────────────────────────────────────────────────────────

@app.post("/ingest")
async def ingest_documents(request: IngestRequest):
    """
    Ingest documents into the local vector store.
    Accepts file paths or URLs. Processing is async.
    """
    store = PathfinderVectorStore()
    results = []

    for doc_path in request.document_paths:
        try:
            doc_id = store.ingest(doc_path)
            results.append({"path": doc_path, "status": "ingested", "doc_id": doc_id})
        except Exception as e:
            results.append({"path": doc_path, "status": "failed", "error": str(e)})

    return {"ingested": len([r for r in results if r["status"] == "ingested"]),
            "failed": len([r for r in results if r["status"] == "failed"]),
            "results": results}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _sse_event(event_type: str, data: dict) -> str:
    """Format a Server-Sent Event string."""
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
