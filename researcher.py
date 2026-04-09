"""
researcher.py — Researcher Agent

Responsibilities:
- Run targeted web searches using Tavily
- Retrieve relevant chunks from local vector store via LlamaIndex
- Expand query variants to maximize recall
- Write results to shared ResearchState

Model: GPT-4o
Rationale: Superior tool-calling reliability vs other frontier models.
           Function execution accuracy is critical here — a missed
           tool call drops source coverage for downstream agents.
"""

import json
import logging
from typing import List

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults

from src.memory.state import ResearchState, SourceChunk
from src.memory.vector_store import PathfinderVectorStore
from configs.settings import settings

logger = logging.getLogger(__name__)


# ── Tool definitions ────────────────────────────────────────────────────────

@tool
def web_search(query: str, max_results: int = 8) -> List[dict]:
    """
    Search the live web for regulatory updates, filings, and news.
    Returns a list of results with title, url, and content snippet.
    Use targeted, specific queries. Run multiple searches for different
    angles of the same topic rather than one broad query.
    """
    tavily = TavilySearchResults(max_results=max_results)
    results = tavily.invoke(query)
    logger.info(f"[Researcher] Web search '{query}' returned {len(results)} results")
    return results


@tool
def retrieve_documents(query: str, top_k: int = 6) -> List[dict]:
    """
    Query the local vector store of ingested company documents and
    past filings. Uses recursive retrieval with metadata filtering
    for precision on multi-page PDFs. Returns chunks with source
    provenance and relevance scores.
    """
    store = PathfinderVectorStore()
    chunks = store.query(query, top_k=top_k)
    logger.info(f"[Researcher] Doc retrieval '{query}' returned {len(chunks)} chunks")
    return chunks


@tool
def expand_query(original_query: str) -> List[str]:
    """
    Generate 3-5 alternative phrasings of the research query to
    maximize recall across different source vocabularies. Returns
    a list of search strings.
    """
    # In production this calls GPT-4o-mini for cost efficiency
    # Here we return a structured expansion for demonstration
    expansions = [
        original_query,
        f"latest {original_query} 2026",
        f"{original_query} regulatory update",
        f"{original_query} compliance requirements",
        f"{original_query} SEC filing disclosure",
    ]
    return expansions[:4]


# ── Agent definition ─────────────────────────────────────────────────────────

RESEARCHER_SYSTEM_PROMPT = """You are the Researcher Agent in the Pathfinder multi-agent pipeline.

Your job is to gather comprehensive, high-quality evidence for the research query.
You have access to three tools:
1. web_search — search the live web for current regulatory and competitor information
2. retrieve_documents — query the local vector store of ingested company documents
3. expand_query — generate alternative query variants for broader coverage

INSTRUCTIONS:
- Always expand the query first to identify search angles
- Run at least 3 distinct web searches covering different aspects
- Always retrieve from local documents to surface internal conflicts
- Be exhaustive — downstream agents can filter; they cannot retrieve what you miss
- Tag each result with its source URL or document name

OUTPUT FORMAT:
Return a JSON object with:
{
  "web_results": [...],
  "doc_chunks": [...],
  "queries_run": [...],
  "coverage_notes": "Brief note on what you searched and any gaps"
}
"""


class ResearcherAgent:
    """
    GPT-4o powered Researcher Agent.
    Executes web searches and document retrieval in parallel,
    then writes results to shared ResearchState.
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            model="gpt-4o",
            temperature=0,
            api_key=settings.OPENAI_API_KEY,
        ).bind_tools([web_search, retrieve_documents, expand_query])

        self.tools = {
            "web_search": web_search,
            "retrieve_documents": retrieve_documents,
            "expand_query": expand_query,
        }

    def run(self, state: ResearchState) -> ResearchState:
        """
        Main entry point called by LangGraph orchestrator.
        Reads query from state, runs research, writes results back.
        """
        logger.info(f"[Researcher] Starting — iteration {state['loop_iteration']}")

        messages = [
            SystemMessage(content=RESEARCHER_SYSTEM_PROMPT),
            HumanMessage(content=f"Research query: {state['query']}\n\n"
                                  f"Previous queries run: {state['researcher_queries_run']}\n"
                                  f"Loop iteration: {state['loop_iteration']}\n\n"
                                  f"If this is iteration > 0, the Verifier found low confidence. "
                                  f"Try different search angles to find better sources."),
        ]

        # Agentic tool-calling loop
        web_results = []
        doc_chunks = []
        queries_run = []

        response = self.llm.invoke(messages)

        # Process tool calls
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            if tool_name == "expand_query":
                queries = self.tools[tool_name].invoke(tool_args)
                queries_run.extend(queries)

            elif tool_name == "web_search":
                results = self.tools[tool_name].invoke(tool_args)
                web_results.extend(results)
                queries_run.append(tool_args.get("query", ""))

            elif tool_name == "retrieve_documents":
                chunks = self.tools[tool_name].invoke(tool_args)
                doc_chunks.extend(chunks)
                queries_run.append(tool_args.get("query", ""))

        logger.info(
            f"[Researcher] Done — {len(web_results)} web results, "
            f"{len(doc_chunks)} doc chunks, {len(queries_run)} queries"
        )

        # Write to shared state
        state["researcher_web_results"] = web_results
        state["researcher_doc_chunks"] = doc_chunks
        state["researcher_queries_run"] = list(set(queries_run))
        state["researcher_done"] = True

        return state
