"""
state.py — Shared ResearchState across all Pathfinder agents.

Every agent reads from and writes to this TypedDict.
LangGraph uses this as the canonical state object passed
through the graph at each node transition.
"""

from typing import TypedDict, Annotated, List, Optional
from datetime import datetime
import operator


class SourceChunk(TypedDict):
    """A single retrieved source chunk with provenance."""
    content: str
    source: str
    page: Optional[int]
    score: float
    metadata: dict


class ConflictRecord(TypedDict):
    """A detected conflict between two sources."""
    source_a: str
    source_b: str
    conflict_description: str
    severity: str  # "LOW", "MEDIUM", "HIGH"


class CitationRecord(TypedDict):
    """A verified claim-to-source citation."""
    claim: str
    source: str
    confidence: float
    verified: bool


class ResearchState(TypedDict):
    """
    Canonical shared state for the Pathfinder multi-agent pipeline.

    All agents read and write to this object. LangGraph manages
    transitions and ensures state consistency across nodes.

    Fields prefixed with `researcher_`, `synthesizer_`, `verifier_`
    are written exclusively by their respective agents. Fields without
    a prefix are readable and writable by all agents.
    """

    # ── Input ──────────────────────────────────────────────────────
    query: str                          # Original user research query
    session_id: str                     # Unique run identifier
    started_at: str                     # ISO timestamp

    # ── Researcher outputs ─────────────────────────────────────────
    researcher_web_results: Annotated[List[dict], operator.add]
    researcher_doc_chunks: Annotated[List[SourceChunk], operator.add]
    researcher_queries_run: Annotated[List[str], operator.add]
    researcher_done: bool

    # ── Synthesizer outputs ────────────────────────────────────────
    synthesizer_draft: str              # Raw synthesis draft
    synthesizer_conflicts: List[ConflictRecord]
    synthesizer_summary: str
    synthesizer_risk_level: str         # "LOW", "MEDIUM", "HIGH", "CRITICAL"

    # ── Verifier outputs ───────────────────────────────────────────
    verifier_citations: List[CitationRecord]
    verifier_confidence_score: float    # 0.0 - 1.0
    verifier_failed_claims: List[str]   # Claims that could not be verified
    verifier_approved: bool             # True if confidence >= threshold

    # ── Loop control ───────────────────────────────────────────────
    loop_iteration: int                 # Current iteration count
    max_iterations: int                 # Hard cap (default: 3)
    confidence_threshold: float         # Minimum score to exit loop (default: 0.85)

    # ── Final output ───────────────────────────────────────────────
    final_report: Optional[str]
    final_citations: Optional[List[CitationRecord]]
    processing_time_sec: Optional[float]
    error: Optional[str]


def initial_state(query: str, session_id: str) -> ResearchState:
    """Factory to initialize a clean ResearchState for a new run."""
    return ResearchState(
        query=query,
        session_id=session_id,
        started_at=datetime.utcnow().isoformat(),
        researcher_web_results=[],
        researcher_doc_chunks=[],
        researcher_queries_run=[],
        researcher_done=False,
        synthesizer_draft="",
        synthesizer_conflicts=[],
        synthesizer_summary="",
        synthesizer_risk_level="LOW",
        verifier_citations=[],
        verifier_confidence_score=0.0,
        verifier_failed_claims=[],
        verifier_approved=False,
        loop_iteration=0,
        max_iterations=3,
        confidence_threshold=0.85,
        final_report=None,
        final_citations=None,
        processing_time_sec=None,
        error=None,
    )
