"""
synthesizer.py — Synthesizer Agent

Responsibilities:
- Cross-reference web results against local document chunks
- Detect conflicts between sources
- Generate a structured risk assessment draft
- Assign risk level based on conflict severity and coverage

Model: Claude 3.5 Sonnet (Anthropic)
Rationale: Superior prose quality and structural adherence on long-form
           synthesis tasks. Tested against GPT-4o on the same prompts —
           Claude consistently produced better-formatted citations and
           cleaner section delineation in the final report structure.
"""

import logging
from typing import List

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage

from src.memory.state import ResearchState, ConflictRecord
from configs.settings import settings

logger = logging.getLogger(__name__)


SYNTHESIZER_SYSTEM_PROMPT = """You are the Synthesizer Agent in the Pathfinder multi-agent pipeline.

You receive:
1. Web search results from the Researcher Agent (live regulatory/competitor data)
2. Document chunks from the local vector store (internal company documents)

Your job:
1. CROSS-REFERENCE: Compare findings across all sources. Find where they agree, 
   where they conflict, and where internal documents may be out of date.

2. DETECT CONFLICTS: Explicitly identify every case where:
   - A new regulation contradicts current company policy
   - Two sources give conflicting information about the same topic
   - An internal document references a standard that has been superseded

3. ASSESS RISK: Assign an overall risk level (LOW / MEDIUM / HIGH / CRITICAL)
   based on the materiality of detected conflicts.

4. DRAFT REPORT: Produce a structured research report with:
   - Executive Summary (2-3 sentences)
   - Key Findings (bulleted, source-tagged)
   - Conflicts Detected (each with Source A vs Source B comparison)
   - Risk Assessment
   - Recommended Actions

FORMAT every claim as: "Claim text [SOURCE: document_name_or_url, page/section]"
This format is required for the Verifier Agent to perform citation checking.

Be precise. Be structured. Do not paraphrase sources in ways that change their meaning.
"""


class SynthesizerAgent:
    """
    Claude 3.5 Sonnet powered Synthesizer Agent.
    Cross-references all gathered sources, detects conflicts,
    and produces a structured risk assessment draft.
    """

    def __init__(self):
        self.llm = ChatAnthropic(
            model="claude-3-5-sonnet-20241022",
            temperature=0.1,   # Slight temperature for prose fluency
            max_tokens=4096,
            api_key=settings.ANTHROPIC_API_KEY,
        )

    def _format_sources(self, state: ResearchState) -> str:
        """Format all gathered sources into a readable context block."""
        sections = []

        if state["researcher_web_results"]:
            sections.append("=== WEB SEARCH RESULTS ===")
            for i, result in enumerate(state["researcher_web_results"][:12]):
                sections.append(
                    f"[WEB-{i+1}] {result.get('title', 'No title')}\n"
                    f"URL: {result.get('url', 'N/A')}\n"
                    f"Content: {result.get('content', '')[:800]}\n"
                )

        if state["researcher_doc_chunks"]:
            sections.append("\n=== LOCAL DOCUMENT CHUNKS ===")
            for i, chunk in enumerate(state["researcher_doc_chunks"][:10]):
                sections.append(
                    f"[DOC-{i+1}] Source: {chunk.get('source', 'Unknown')}, "
                    f"Page: {chunk.get('page', 'N/A')}\n"
                    f"Content: {chunk.get('content', '')[:600]}\n"
                )

        return "\n".join(sections)

    def _parse_risk_level(self, draft: str) -> str:
        """Extract risk level from synthesizer draft."""
        for level in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
            if level in draft.upper():
                return level
        return "MEDIUM"

    def _extract_conflicts(self, draft: str) -> List[ConflictRecord]:
        """
        Parse conflict records from the draft.
        In production this uses a structured output parser.
        """
        conflicts = []
        lines = draft.split("\n")
        in_conflicts = False

        for line in lines:
            if "conflict" in line.lower() and "detect" in line.lower():
                in_conflicts = True
            if in_conflicts and "vs" in line.lower() and "[source" in line.lower():
                conflicts.append(ConflictRecord(
                    source_a="Extracted source A",
                    source_b="Extracted source B",
                    conflict_description=line.strip(),
                    severity="HIGH",
                ))

        return conflicts

    def run(self, state: ResearchState) -> ResearchState:
        """
        Main entry point called by LangGraph orchestrator.
        Reads gathered sources from state, synthesizes, writes draft back.
        """
        logger.info(f"[Synthesizer] Starting — iteration {state['loop_iteration']}")

        formatted_sources = self._format_sources(state)
        failed_claims = state.get("verifier_failed_claims", [])

        retry_context = ""
        if failed_claims:
            retry_context = (
                f"\n\nIMPORTANT — Previous Verifier pass failed on these claims:\n"
                + "\n".join(f"- {c}" for c in failed_claims)
                + "\n\nRevise these claims with stronger source grounding. "
                  "Only assert what is directly supported by the sources above."
            )

        messages = [
            SystemMessage(content=SYNTHESIZER_SYSTEM_PROMPT),
            HumanMessage(
                content=f"Research query: {state['query']}\n\n"
                        f"Sources gathered:\n{formatted_sources}"
                        f"{retry_context}"
            ),
        ]

        response = self.llm.invoke(messages)
        draft = response.content

        logger.info(f"[Synthesizer] Draft produced — {len(draft)} chars")

        state["synthesizer_draft"] = draft
        state["synthesizer_conflicts"] = self._extract_conflicts(draft)
        state["synthesizer_risk_level"] = self._parse_risk_level(draft)
        state["synthesizer_summary"] = draft[:500]  # First 500 chars as summary

        return state
