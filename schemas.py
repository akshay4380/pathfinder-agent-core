"""
schemas.py — Pydantic request/response models for Pathfinder API.
"""

from typing import List, Optional
from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    query: str = Field(..., description="The research question or topic to investigate")
    session_id: Optional[str] = Field(None, description="Optional session ID for tracking")
    max_iterations: Optional[int] = Field(3, description="Max self-correction loop iterations")
    confidence_threshold: Optional[float] = Field(0.85, description="Minimum confidence to approve")

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What are the latest SEC AI disclosure requirements for 2026?",
                "session_id": "research-session-001",
                "max_iterations": 3,
                "confidence_threshold": 0.85,
            }
        }


class CitationRecord(BaseModel):
    claim: str
    source: str
    confidence: float
    verified: bool


class ConflictRecord(BaseModel):
    source_a: str
    source_b: str
    conflict_description: str
    severity: str


class ResearchResponse(BaseModel):
    session_id: str
    query: str
    report: str
    risk_level: str
    confidence_score: float
    loop_iterations: int
    processing_time_sec: float
    citations: List[CitationRecord]
    conflicts: List[ConflictRecord]


class StatusResponse(BaseModel):
    session_id: str
    status: str  # "running" | "complete" | "failed"
    current_agent: Optional[str]
    loop_iteration: int
    confidence_score: Optional[float]


class IngestRequest(BaseModel):
    document_paths: List[str] = Field(
        ..., description="List of file paths or URLs to ingest"
    )
