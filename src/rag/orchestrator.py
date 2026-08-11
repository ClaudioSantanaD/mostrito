"""RAG Orchestrator for multi-domain knowledge retrieval.

This module implements the RAG logic layer that coordinates:
1. Domain-aware embedding model selection
2. Semantic search across vector database
3. Reranking with cross-encoder for cybersecurity queries
4. Citation extraction and formatting for LLM context
"""

import logging
import time
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

from ..document.vectordb import VectorDBManager, SearchResult
from ..document.embeddings import (
    BaseEmbedder,
    EmbedderFactory,
    SecureBERTEmbedder,
)
from ..routing.domain_router import DomainDetection

logger = logging.getLogger(__name__)


@dataclass
class Citation:
    """Citation information for a retrieved document chunk.
    
    Attributes:
        source_id: Unique identifier for the source document
        title: Title or name of the source document
        chunk_content: The actual content of the retrieved chunk
        relevance_score: Similarity/relevance score (0.0-1.0)
        domain: Technical domain of the source
        has_code: Whether the chunk contains code
        metadata: Additional metadata from the source
    """

    source_id: str
    title: str
    chunk_content: str
    relevance_score: float
    domain: str
    has_code: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def format_for_llm(self) -> str:
        """Format citation for inclusion in LLM prompt.
        
        Returns:
            Formatted string with source information and content
        """
        code_marker = " [CODE]" if self.has_code else ""
        header = f"[Source: {self.title} | Domain: {self.domain} | Score: {self.relevance_score:.2f}{code_marker}]"
        return f"{header}\n{self.chunk_content}\n"

    def format_for_display(self) -> str:
        """Format citation for display to user.
        
        Returns:
            User-friendly citation string
        """
        return f"• {self.title} (Domain: {self.domain}, Relevance: {self.relevance_score:.0%})"


@dataclass
class RAGResult:
    """Result from RAG retrieval operation.
    
    Attributes:
        query: Original query text
        detected_domains: List of detected domains with confidence
        selected_domain: Primary domain selected for retrieval
        citations: List of retrieved citations
        context_for_llm: Formatted context string for LLM prompt
        retrieval_time_ms: Time taken for retrieval in milliseconds
        reranked: Whether results were reranked with cross-encoder
        embedding_model_used: Name of embedding model used
    """

    query: str
    detected_domains: List[DomainDetection]
    selected_domain: str
    citations: List[Citation]
    context_for_llm: str
    retrieval_time_ms: float
    reranked: bool = False
    embedding_model_used: str = ""

    @property
    def num_citations(self) -> int:
        """Number of citations retrieved."""
        return len(self.citations)

    @property
    def has_code_examples(self) -> bool:
        """Whether any citations contain code."""
        return any(c.has_code for c in self.citations)

    def get_citations_display(self) -> str:
        """Get formatted citations for display to user.
        
        Returns:
            Formatted string with all citations
        """
        if not self.citations:
            return "No sources found."
        
        lines = ["Sources:"]
        for citation in self.citations:
            lines.append(citation.format_for_display())
        return "\n".join(lines)


@dataclass
class RAGConfig:
    """Configuration for RAG Orchestrator.
    
    Attributes:
        top_k: Number of chunks to retrieve per domain
        min_similarity_threshold: Minimum similarity score to include (0.0-1.0)
        max_context_length: Maximum total context length in characters
        enable_reranking: Whether to enable reranking for cybersecurity
        rerank_top_k: Number of results to keep after reranking
        include_metadata_in_context: Whether to include metadata in LLM context
        prioritize_code_chunks: Whether to boost chunks containing code
    """

    top_k: int = 5
    min_similarity_threshold: float = 0.3
    max_context_length: int = 8000
    enable_reranking: bool = True
    rerank_top_k: int = 3
    include_metadata_in_context: bool = True
    prioritize_code_chunks: bool = True


class RAGOrchestrator:
    """Orchestrator for RAG pipeline with domain-aware retrieval.
    
    This class implements the RAG logic layer that coordinates:
    - Domain detection and embedding model selection
    - Semantic search in appropriate vector database collections
    - Reranking with SecureBERT cross-encoder for cybersecurity
    - Citation extraction and formatting for LLM consumption
    
    Requirements: 5.1, 5.2, 5.3, 5.5, 5.6
    """

    def __init__(
        self,
        vectordb_manager: VectorDBManager,
        embedder_factory: Optional[EmbedderFactory] = None,
        config: Optional[RAGConfig] = None,
    ):
        """Initialize RAG Orchestrator.
        
        Args:
            vectordb_manager: VectorDB manager for storage operations
            embedder_factory: Factory for creating embedders (optional)
            config: RAG configuration (optional)
        """
        self.vectordb = vectordb_manager
        self.embedder_factory = embedder_factory or EmbedderFactory()
        self.config = config or RAGConfig()

        # Cache for reranker (only load when needed)
        self._reranker: Optional[SecureBERTEmbedder] = None

        logger.info(
            f"RAGOrchestrator initialized (top_k={self.config.top_k}, "
            f"reranking={'enabled' if self.config.enable_reranking else 'disabled'})"
        )

    def retrieve(
        self,
        query: str,
        detected_domains: List[DomainDetection],
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> RAGResult:
        """Retrieve relevant context for a query using domain-aware search.
        
        This is the main entry point for RAG retrieval. It:
        1. Selects the primary domain and appropriate embedding model
        2. Performs semantic search in the vector database
        3. Optionally reranks results for cybersecurity queries
        4. Formats citations and context for LLM consumption
        
        Args:
            query: User query text
            detected_domains: List of detected domains with confidence scores
            filter_metadata: Optional metadata filters for search
        
        Returns:
            RAGResult with retrieved citations and formatted context
        
        Requirements: 5.1, 5.2, 5.3, 5.5, 5.6
        """
        start_time = time.time()

        # Step 1: Select primary domain (highest confidence)
        if not detected_domains:
            logger.warning("No domains detected, using default 'cybersecurity'")
            selected_domain = "cybersecurity"
            embedding_model_type = "securebert"
        else:
            selected_domain = detected_domains[0].domain
            embedding_model_type = self.vectordb.DOMAIN_EMBEDDINGS.get(
                selected_domain, "nomic"
            )

        logger.info(
            f"Selected domain: '{selected_domain}' with embedding model: '{embedding_model_type}'"
        )

        # Step 2: Get appropriate embedder for domain
        embedder = self.embedder_factory.create_embedder_by_type(
            embedding_model_type, cache=True
        )
        embedder.load()

        try:
            # Step 3: Perform semantic search
            search_results = self._semantic_search(
                query=query,
                domain=selected_domain,
                embedder=embedder,
                filter_metadata=filter_metadata,
            )

            # Step 4: Apply reranking for cybersecurity domain
            reranked = False
            if (
                self.config.enable_reranking
                and selected_domain == "cybersecurity"
                and len(search_results) > 0
            ):
                search_results = self._rerank_results(query, search_results)
                reranked = True

            # Step 5: Convert to citations
            citations = self._create_citations(search_results, selected_domain)

            # Step 6: Format context for LLM
            context_for_llm = self._format_context_for_llm(citations)

            # Calculate retrieval time
            retrieval_time_ms = (time.time() - start_time) * 1000

            result = RAGResult(
                query=query,
                detected_domains=detected_domains,
                selected_domain=selected_domain,
                citations=citations,
                context_for_llm=context_for_llm,
                retrieval_time_ms=retrieval_time_ms,
                reranked=reranked,
                embedding_model_used=embedding_model_type,
            )

            logger.info(
                f"RAG retrieval completed: {result.num_citations} citations, "
                f"{retrieval_time_ms:.0f}ms, reranked={reranked}"
            )

            return result

        except Exception as e:
            logger.error(f"Error during RAG retrieval: {e}", exc_info=True)
            # Return empty result on error
            return RAGResult(
                query=query,
                detected_domains=detected_domains,
                selected_domain=selected_domain,
                citations=[],
                context_for_llm="",
                retrieval_time_ms=(time.time() - start_time) * 1000,
                embedding_model_used=embedding_model_type,
            )

    def _semantic_search(
        self,
        query: str,
        domain: str,
        embedder: BaseEmbedder,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Perform semantic search in vector database.
        
        Args:
            query: Search query
            domain: Domain to search in
            embedder: Embedder to use for query encoding
            filter_metadata: Optional metadata filters
        
        Returns:
            List of SearchResult objects
        
        Requirements: 5.1, 5.2
        """
        logger.debug(f"Performing semantic search in domain '{domain}'")

        # Perform search using VectorDBManager
        search_results = self.vectordb.search(
            query=query,
            domain=domain,
            top_k=self.config.top_k,
            embedder=embedder,
            filter_metadata=filter_metadata,
        )

        # Filter by minimum similarity threshold
        filtered_results = [
            r for r in search_results if r.score >= self.config.min_similarity_threshold
        ]

        logger.debug(
            f"Semantic search returned {len(search_results)} results, "
            f"{len(filtered_results)} after filtering (threshold={self.config.min_similarity_threshold})"
        )

        return filtered_results

    def _rerank_results(
        self, query: str, search_results: List[SearchResult]
    ) -> List[SearchResult]:
        """Rerank search results using SecureBERT cross-encoder.
        
        This method uses SecureBERT2.0 as a cross-encoder to compute
        more accurate relevance scores for cybersecurity queries.
        
        Args:
            query: Original query
            search_results: Initial search results to rerank
        
        Returns:
            Reranked list of SearchResult objects
        
        Requirements: 5.3
        """
        if not search_results:
            return search_results

        logger.debug(f"Reranking {len(search_results)} results with SecureBERT cross-encoder")

        # Lazy load reranker
        if self._reranker is None:
            self._reranker = SecureBERTEmbedder()
            self._reranker.load()

        try:
            # Extract documents for reranking
            documents = [r.content for r in search_results]

            # Perform reranking
            rerank_result = self._reranker.rerank(
                query=query, documents=documents, top_k=self.config.rerank_top_k
            )

            # Reorder search results based on reranking
            reranked_results = []
            for idx in rerank_result.ranked_indices:
                result = search_results[idx]
                # Update score with reranked score
                result.score = rerank_result.scores[idx]
                reranked_results.append(result)

            logger.debug(
                f"Reranking completed: kept top {len(reranked_results)} results"
            )

            return reranked_results

        except Exception as e:
            logger.error(f"Error during reranking: {e}", exc_info=True)
            # Return original results on error
            return search_results

    def _create_citations(
        self, search_results: List[SearchResult], domain: str
    ) -> List[Citation]:
        """Convert search results to Citation objects.
        
        Args:
            search_results: Search results from vector database
            domain: Domain of the results
        
        Returns:
            List of Citation objects
        
        Requirements: 5.5
        """
        citations = []

        for result in search_results:
            # Extract title from metadata or use document_id
            title = result.metadata.get("title", result.document_id)
            if not title or title == result.document_id:
                # Try to extract from document_id (e.g., "doc_123" -> "Document 123")
                title = f"Document {result.document_id.split('_')[-1]}"

            citation = Citation(
                source_id=result.document_id,
                title=title,
                chunk_content=result.content,
                relevance_score=result.score,
                domain=domain,
                has_code=result.metadata.get("has_code", False),
                metadata=result.metadata,
            )
            citations.append(citation)

        # Optionally prioritize code chunks
        if self.config.prioritize_code_chunks:
            citations = self._prioritize_code_chunks(citations)

        return citations

    def _prioritize_code_chunks(self, citations: List[Citation]) -> List[Citation]:
        """Reorder citations to prioritize those with code.
        
        Args:
            citations: List of citations
        
        Returns:
            Reordered list with code chunks first
        """
        code_citations = [c for c in citations if c.has_code]
        non_code_citations = [c for c in citations if not c.has_code]

        # Combine: code chunks first, then non-code
        return code_citations + non_code_citations

    def _format_context_for_llm(self, citations: List[Citation]) -> str:
        """Format citations into context string for LLM prompt.
        
        This method creates a formatted string that includes all retrieved
        citations with their metadata, suitable for inclusion in an LLM prompt.
        
        Args:
            citations: List of citations to format
        
        Returns:
            Formatted context string
        
        Requirements: 5.5
        """
        if not citations:
            return ""

        # Build context with citations
        context_parts = ["Retrieved Context:\n"]

        total_length = 0
        included_citations = []

        for i, citation in enumerate(citations, 1):
            formatted = citation.format_for_llm()
            citation_length = len(formatted)

            # Check if adding this citation would exceed max context length
            if total_length + citation_length > self.config.max_context_length:
                logger.debug(
                    f"Reached max context length ({self.config.max_context_length}), "
                    f"included {len(included_citations)}/{len(citations)} citations"
                )
                break

            context_parts.append(f"\n--- Citation {i} ---\n{formatted}")
            included_citations.append(citation)
            total_length += citation_length

        # Add summary footer
        context_parts.append(
            f"\n--- End of Retrieved Context ({len(included_citations)} sources) ---\n"
        )

        return "".join(context_parts)

    def retrieve_multi_domain(
        self,
        query: str,
        detected_domains: List[DomainDetection],
        top_k_per_domain: int = 3,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, RAGResult]:
        """Retrieve context from multiple domains.
        
        This method performs retrieval across multiple detected domains,
        useful for multi-domain queries.
        
        Args:
            query: User query
            detected_domains: List of detected domains
            top_k_per_domain: Number of results per domain
            filter_metadata: Optional metadata filters
        
        Returns:
            Dictionary mapping domain to RAGResult
        
        Requirements: 5.6
        """
        results = {}

        # Save original top_k
        original_top_k = self.config.top_k

        try:
            # Temporarily set top_k for multi-domain retrieval
            self.config.top_k = top_k_per_domain

            for domain_detection in detected_domains:
                # Create single-domain detection list
                single_domain = [domain_detection]

                # Retrieve for this domain
                result = self.retrieve(
                    query=query,
                    detected_domains=single_domain,
                    filter_metadata=filter_metadata,
                )

                results[domain_detection.domain] = result

        finally:
            # Restore original top_k
            self.config.top_k = original_top_k

        logger.info(
            f"Multi-domain retrieval completed for {len(results)} domains"
        )

        return results

    def get_reranker_loaded(self) -> bool:
        """Check if reranker is currently loaded in memory."""
        return self._reranker is not None and self._reranker.is_loaded

    def unload_reranker(self) -> None:
        """Unload reranker from memory to free resources."""
        if self._reranker is not None and self._reranker.is_loaded:
            logger.info("Unloading SecureBERT reranker from memory")
            self._reranker.unload()
            self._reranker = None

    def close(self) -> None:
        """Close RAG orchestrator and cleanup resources."""
        logger.info("Closing RAGOrchestrator...")

        # Unload reranker if loaded
        self.unload_reranker()

        # Clear embedder factory cache
        self.embedder_factory.clear_cache()

        logger.info("RAGOrchestrator closed")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

    def __del__(self):
        """Destructor - ensure cleanup."""
        if hasattr(self, "_reranker") and self._reranker is not None:
            self.unload_reranker()
