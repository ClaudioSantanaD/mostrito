"""RAG (Retrieval-Augmented Generation) module for multi-domain knowledge retrieval.

This module provides the orchestration layer for the RAG pipeline, coordinating
between domain detection, embedding model selection, vector search, and reranking.
"""

from .orchestrator import RAGOrchestrator, RAGConfig, RAGResult, Citation

__all__ = [
    "RAGOrchestrator",
    "RAGConfig",
    "RAGResult",
    "Citation",
]
