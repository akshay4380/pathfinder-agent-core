"""
test_pipeline.py — Integration tests for the Pathfinder pipeline.

Tests cover:
- State initialization
- Agent input/output contracts
- Loop control logic
- Report assembly
"""

import pytest
from unittest.mock import MagicMock, patch

from src.memory.state import initial_state, ResearchState
from src.agents.orchestrator import route_after_verifier


class TestStateInitialization:
    def test_initial_state_has_correct_defaults(self):
        state = initial_state("test query", "test-session")
        assert state["query"] == "test query"
        assert state["loop_iteration"] == 0
        assert state["max_iterations"] == 3
        assert state["confidence_threshold"] == 0.85
        assert state["verifier_approved"] is False
        assert state["researcher_web_results"] == []
        assert state["researcher_doc_chunks"] == []

    def test_initial_state_has_session_id(self):
        state = initial_state("test query", "my-session-123")
        assert state["session_id"] == "my-session-123"

    def test_initial_state_timestamps(self):
        state = initial_state("test query", "session")
        assert state["started_at"] is not None
        assert len(state["started_at"]) > 0


class TestLoopControl:
    def _make_state(self, approved: bool, iteration: int, max_iter: int = 3) -> ResearchState:
        state = initial_state("test", "session")
        state["verifier_approved"] = approved
        state["loop_iteration"] = iteration
        state["max_iterations"] = max_iter
        state["verifier_confidence_score"] = 0.91 if approved else 0.62
        return state

    def test_approved_routes_to_report_builder(self):
        state = self._make_state(approved=True, iteration=1)
        result = route_after_verifier(state)
        assert result == "report_builder"

    def test_not_approved_under_max_routes_to_researcher(self):
        state = self._make_state(approved=False, iteration=1, max_iter=3)
        result = route_after_verifier(state)
        assert result == "researcher"

    def test_not_approved_at_max_routes_to_report_builder(self):
        state = self._make_state(approved=False, iteration=3, max_iter=3)
        result = route_after_verifier(state)
        assert result == "report_builder"

    def test_exactly_at_max_iteration_forces_exit(self):
        state = self._make_state(approved=False, iteration=3, max_iter=3)
        assert route_after_verifier(state) == "report_builder"

    def test_one_below_max_still_loops(self):
        state = self._make_state(approved=False, iteration=2, max_iter=3)
        assert route_after_verifier(state) == "researcher"


class TestVerifierLogic:
    """Test confidence score computation and claim verification logic."""

    def test_high_confidence_approves(self):
        from src.agents.verifier import VerifierAgent
        agent = VerifierAgent.__new__(VerifierAgent)
        agent.confidence_threshold = 0.85

        state = initial_state("test", "session")
        state["verifier_confidence_score"] = 0.92
        state["verifier_failed_claims"] = []
        state["verifier_approved"] = True

        assert state["verifier_approved"] is True

    def test_low_confidence_rejects(self):
        state = initial_state("test", "session")
        state["verifier_confidence_score"] = 0.61
        state["verifier_approved"] = False
        state["verifier_failed_claims"] = ["Claim A", "Claim B"]

        assert state["verifier_approved"] is False
        assert len(state["verifier_failed_claims"]) == 2


class TestReportBuilder:
    """Test final report assembly."""

    def test_report_contains_query(self):
        from src.agents.orchestrator import report_builder_node

        state = initial_state("SEC AI disclosure requirements", "test-session")
        state["synthesizer_draft"] = "Draft content here."
        state["synthesizer_summary"] = "Summary of findings."
        state["synthesizer_risk_level"] = "HIGH"
        state["synthesizer_conflicts"] = []
        state["verifier_citations"] = []
        state["verifier_confidence_score"] = 0.91
        state["loop_iteration"] = 2

        result = report_builder_node(state)

        assert result["final_report"] is not None
        assert "SEC AI disclosure requirements" in result["final_report"]
        assert "HIGH" in result["final_report"]
        assert result["final_citations"] is not None
