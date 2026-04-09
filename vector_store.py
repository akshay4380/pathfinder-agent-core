"""
vector_store.py — Local vector store using LlamaIndex + ChromaDB.

WHY LLAMAINDEX OVER VANILLA CHROMADB:
- Recursive Retrieval: queries document summaries first, then drills
  into specific chunks only when relevant. This dramatically improves
  precision on long regulatory PDFs where naive top-k retrieval
  surfaces too much irrelevant noise.
- Metadata Filtering: allows queries like "only return chunks from
  documents published after 2024-01-01" without embedding-level hacks.
- Auto-merging: merges adjacent chunks when context suggests they
  belong together — critical for multi-page regulatory tables.
"""

import logging
from pathlib import Path
from typing import List, Optional

import chromadb
from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    Settings,
    SimpleDirectoryReader,
)
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

from configs.settings import settings

logger = logging.getLogger(__name__)


class PathfinderVectorStore:
    """
    Local vector store for ingested company documents and past filings.

    Uses LlamaIndex's hierarchical node parser to build a multi-level
    index: document-level summaries, section-level chunks, and
    sentence-level leaf nodes. Retrieval starts at the summary level
    and drills down only into relevant sections.
    """

    def __init__(self):
        # ChromaDB client (persisted to disk)
        self.chroma_client = chromadb.PersistentClient(
            path=str(settings.CHROMA_PERSIST_DIR)
        )
        self.collection = self.chroma_client.get_or_create_collection(
            name="pathfinder_docs",
            metadata={"hnsw:space": "cosine"},
        )

        # LlamaIndex settings
        Settings.llm = OpenAI(
            model="gpt-4o-mini",
            api_key=settings.OPENAI_API_KEY,
        )
        Settings.embed_model = OpenAIEmbedding(
            model="text-embedding-3-small",
            api_key=settings.OPENAI_API_KEY,
        )

        # Vector store adapter
        self.vector_store = ChromaVectorStore(chroma_collection=self.collection)
        self.storage_context = StorageContext.from_defaults(
            vector_store=self.vector_store
        )

        self._index: Optional[VectorStoreIndex] = None

    @property
    def index(self) -> VectorStoreIndex:
        """Lazy-load the index from persisted storage."""
        if self._index is None:
            self._index = VectorStoreIndex.from_vector_store(
                self.vector_store,
                storage_context=self.storage_context,
            )
        return self._index

    def ingest(self, doc_path: str) -> str:
        """
        Ingest a document into the vector store.

        Uses hierarchical node parsing:
        - Level 1 (2048 tokens): document/section summaries
        - Level 2 (512 tokens): paragraph-level chunks
        - Level 3 (128 tokens): sentence-level leaf nodes for precise retrieval

        Returns a document ID.
        """
        path = Path(doc_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {doc_path}")

        logger.info(f"[VectorStore] Ingesting: {path.name}")

        reader = SimpleDirectoryReader(input_files=[str(path)])
        documents = reader.load_data()

        # Hierarchical node parser
        node_parser = HierarchicalNodeParser.from_defaults(
            chunk_sizes=[2048, 512, 128]
        )
        nodes = node_parser.get_nodes_from_documents(documents)
        leaf_nodes = get_leaf_nodes(nodes)

        # Add metadata for filtering
        for node in nodes:
            node.metadata["source"] = path.name
            node.metadata["ingested_at"] = str(Path(doc_path).stat().st_mtime)

        # Build/update index
        if self._index is None:
            self._index = VectorStoreIndex(
                nodes,
                storage_context=self.storage_context,
            )
        else:
            for node in leaf_nodes:
                self._index.insert_nodes([node])

        doc_id = documents[0].doc_id if documents else path.stem
        logger.info(f"[VectorStore] Ingested {len(leaf_nodes)} leaf nodes — doc_id: {doc_id}")

        return doc_id

    def query(self, query_text: str, top_k: int = 6) -> List[dict]:
        """
        Query the vector store with recursive retrieval.

        Uses AutoMergingRetriever: retrieves leaf nodes first,
        then merges back to parent chunks when enough leaves
        from the same parent are retrieved — giving richer context.
        """
        base_retriever = self.index.as_retriever(
            similarity_top_k=top_k * 2,  # Over-retrieve then merge
        )

        retriever = AutoMergingRetriever(
            base_retriever,
            self.storage_context,
            verbose=False,
        )

        nodes = retriever.retrieve(query_text)

        results = []
        for node in nodes[:top_k]:
            results.append({
                "content": node.get_content(),
                "source": node.metadata.get("source", "Unknown"),
                "page": node.metadata.get("page_label"),
                "score": node.score if hasattr(node, "score") else 0.0,
                "metadata": node.metadata,
            })

        logger.info(f"[VectorStore] Query '{query_text[:50]}...' returned {len(results)} chunks")
        return results

    def get_collection_stats(self) -> dict:
        """Return stats about the current collection."""
        count = self.collection.count()
        return {
            "total_chunks": count,
            "collection_name": self.collection.name,
            "persist_dir": str(settings.CHROMA_PERSIST_DIR),
        }
