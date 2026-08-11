"""Unit tests for RAG Orchestrator.

Tests cover:
- Domain-aware embedding model selection
- Semantic search pipeline
- Reranking with cross-encoder for cybersecurity
- Citation extraction and formatting
"""

import pytest
from unittest.mock import Mock, MagicMock, patch
from pathlib import Path

from src.rag.orchestrator import (
    RAGOrchestrator,
    RAGConfig,
    RAGResult,
    Citation,
)
from src.document.vectordb import SearchResult, VectorDBManager
from src.document.embeddings import EmbedderFactory, SecureBERTEmbedder
from src.routing.domain_router import DomainDetection


@pytest.fixture
def mock_vectordb():
    """Create mock VectorDBManager."""
    mock = Mock(spec=VectorDBManager)
    mock.DOMAIN_EMBEDDINGS = {
        "cybersecurity": "securebert",
        "golang": "nomic",
        "python": "nomic",
        "bash": "qwen-shell",
        "networking": "nomic",
    }
    return mock


@pytest.fixture
def mock_embedder_factory():
    """Create mock EmbedderFactory."""
    factory = Mock(spec=EmbedderFactory)
    
    # Create mock embedder
    mock_embedder = Mock()
    mock_embedder.is_loaded = False
    mock_embedder.load = Mock()
    mock_embedder.unload = Mock()
    
    factory.create_embedder_by_type = Mock(return_value=mock_embedder)
    factory.clear_cache = Mock()
    
    return factory


@pytest.fixture
def rag_config():
    """Create RAG configuration for testing."""
    return RAGConfig(
        top_k=5,
        min_similarity_threshold=0.3,
        max_context_length=8000,
        enable_reranking=True,
        rerank_top_k=3,
    )


@pytest.fixture
def rag_orchestrator(mock_vectordb, mock_embedder_factory, rag_config):
    """Create RAG orchestrator for testing."""
    return RAGOrchestrator(
        vectordb_manager=mock_vectordb,
        embedder_factory=mock_embedder_factory,
        config=rag_config,
    )


@pytest.fixture
def sample_search_results():
    """Create sample search results."""
    return [
        SearchResult(
            chunk_id="chunk_1",
            document_id="doc_1",
            content="This is a cybersecurity vulnerability example with SQL injection.",
            distance=0.1,
            metadata={
                "title": "SQL Injection Guide",
                "domain": "cybersecurity",
                "has_code": True,
            },
            score=0.9,
        ),
        SearchResult(
            chunk_id="chunk_2",
            document_id="doc_2",
            content="General security best practices for web applications.",
            distance=0.2,
            metadata={
                "title": "Security Best Practices",
                "domain": "cybersecurity",
                "has_code": False,
            },
            score=0.8,
        ),
        SearchResult(
            chunk_id="chunk_3",
            document_id="doc_3",
            content="Example of secure password hashing in Python using bcrypt.",
            distance=0.25,
            metadata={
                "title": "Password Hashing",
                "domain": "cybersecurity",
                "has_code": True,
            },
            score=0.75,
        ),
    ]


class TestCitation:
    """Tests for Citation dataclass."""

    def test_citation_creation(self):
        """Test creating a citation."""
        citation = Citation(
            source_id="doc_1",
            title="Test Document",
            chunk_content="Test content",
            relevance_score=0.85,
            domain="cybersecurity",
            has_code=True,
        )

        assert citation.source_id == "doc_1"
        assert citation.title == "Test Document"
        assert citation.relevance_score == 0.85
        assert citation.has_code is True

    def test_format_for_llm(self):
        """Test formatting citation for LLM."""
        citation = Citation(
            source_id="doc_1",
            title="SQL Injection Guide",
            chunk_content="Example of SQL injection vulnerability.",
            relevance_score=0.9,
            domain="cybersecurity",
            has_code=True,
        )

        formatted = citation.format_for_llm()

        assert "SQL Injection Guide" in formatted
        assert "cybersecurity" in formatted
        assert "0.90" in formatted
        assert "[CODE]" in formatted
        assert "Example of SQL injection vulnerability." in formatted

    def test_format_for_display(self):
        """Test formatting citation for display."""
        citation = Citation(
            source_id="doc_1",
            title="Security Guide",
            chunk_content="Content",
            relevance_score=0.85,
            domain="cybersecurity",
        )

        display = citation.format_for_display()

        assert "Security Guide" in display
        assert "cybersecurity" in display
        assert "85%" in display


class TestRAGResult:
    """Tests for RAGResult dataclass."""

    def test_rag_result_properties(self):
        """Test RAGResult properties."""
        citations = [
            Citation(
                source_id="doc_1",
                title="Doc 1",
                chunk_content="Content 1",
                relevance_score=0.9,
                domain="cybersecurity",
                has_code=True,
            ),
            Citation(
                source_id="doc_2",
                title="Doc 2",
                chunk_content="Content 2",
                relevance_score=0.8,
                domain="cybersecurity",
                has_code=False,
            ),
        ]

        result = RAGResult(
            query="test query",
            detected_domains=[],
            selected_domain="cybersecurity",
            citations=citations,
            context_for_llm="formatted context",
            retrieval_time_ms=150.0,
            reranked=True,
        )

        assert result.num_citations == 2
        assert result.has_code_examples is True

    def test_get_citations_display(self):
        """Test getting citations display."""
        citations = [
            Citation(
                source_id="doc_1",
                title="Doc 1",
                chunk_content="Content",
                relevance_score=0.9,
                domain="cybersecurity",
            ),
        ]

        result = RAGResult(
            query="test",
            detected_domains=[],
            selected_domain="cybersecurity",
            citations=citations,
            context_for_llm="",
            retrieval_time_ms=100.0,
        )

        display = result.get_citations_display()
        assert "Sources:" in display
        assert "Doc 1" in display


class TestRAGOrchestrator:
    """Tests for RAG Orchestrator."""

    def test_initialization(self, mock_vectordb, mock_embedder_factory, rag_config):
        """Test RAG orchestrator initialization."""
        orchestrator = RAGOrchestrator(
            vectordb_manager=mock_vectordb,
            embedder_factory=mock_embedder_factory,
            config=rag_config,
        )

        assert orchestrator.vectordb == mock_vectordb
        assert orchestrator.embedder_factory == mock_embedder_factory
        assert orchestrator.config == rag_config
        assert orchestrator._reranker is None

    def test_domain_selection_cybersecurity(
        self, rag_orchestrator, mock_vectordb, sample_search_results
    ):
        """Test domain selection for cybersecurity query."""
        # Setup
        detected_domains = [
            DomainDetection(
                domain="cybersecurity", confidence=0.9, keywords=["vulnerability"]
            )
        ]

        mock_vectordb.search.return_value = sample_search_results

        # Execute
        result = rag_orchestrator.retrieve(
            query="How to prevent SQL injection?", detected_domains=detected_domains
        )

        # Verify
        assert result.selected_domain == "cybersecurity"
        assert result.embedding_model_used == "securebert"
        assert result.num_citations > 0

    def test_domain_selection_golang(self, rag_orchestrator, mock_vectordb):
        """Test domain selection for Golang query."""
        # Setup
        detected_domains = [
            DomainDetection(domain="golang", confidence=0.85, keywords=["golang", "go"])
        ]

        mock_vectordb.search.return_value = [
            SearchResult(
                chunk_id="chunk_1",
                document_id="doc_1",
                content="Golang concurrency example",
                distance=0.15,
                metadata={"title": "Go Concurrency", "domain": "golang"},
                score=0.85,
            )
        ]

        # Execute
        result = rag_orchestrator.retrieve(
            query="How to use goroutines?", detected_domains=detected_domains
        )

        # Verify
        assert result.selected_domain == "golang"
        assert result.embedding_model_used == "nomic"

    def test_domain_selection_bash(self, rag_orchestrator, mock_vectordb):
        """Test domain selection for Bash query."""
        # Setup
        detected_domains = [
            DomainDetection(domain="bash", confidence=0.8, keywords=["bash", "script"])
        ]

        mock_vectordb.search.return_value = [
            SearchResult(
                chunk_id="chunk_1",
                document_id="doc_1",
                content="Bash script example",
                distance=0.2,
                metadata={"title": "Bash Scripting", "domain": "bash"},
                score=0.8,
            )
        ]

        # Execute
        result = rag_orchestrator.retrieve(
            query="How to write a bash script?", detected_domains=detected_domains
        )

        # Verify
        assert result.selected_domain == "bash"
        assert result.embedding_model_used == "qwen-shell"

    def test_no_domains_detected_defaults_to_cybersecurity(
        self, rag_orchestrator, mock_vectordb
    ):
        """Test that no detected domains defaults to cybersecurity."""
        # Setup
        mock_vectordb.search.return_value = []

        # Execute
        result = rag_orchestrator.retrieve(query="generic query", detected_domains=[])

        # Verify
        assert result.selected_domain == "cybersecurity"
        assert result.embedding_model_used == "securebert"

    def test_semantic_search_filters_by_threshold(
        self, rag_orchestrator, mock_vectordb
    ):
        """Test that semantic search filters results by similarity threshold."""
        # Setup
        detected_domains = [
            DomainDetection(domain="cybersecurity", confidence=0.9, keywords=[])
        ]

        # Results with varying scores
        search_results = [
            SearchResult(
                chunk_id="chunk_1",
                document_id="doc_1",
                content="High relevance",
                distance=0.1,
                metadata={},
                score=0.9,  # Above threshold
            ),
            SearchResult(
                chunk_id="chunk_2",
                document_id="doc_2",
                content="Low relevance",
                distance=0.8,
                metadata={},
                score=0.2,  # Below threshold (0.3)
            ),
        ]

        mock_vectordb.search.return_value = search_results

        # Mock the reranker to prevent it from changing scores
        with patch.object(rag_orchestrator, '_rerank_results', side_effect=lambda q, r: r):
            # Execute
            result = rag_orchestrator.retrieve(
                query="test query", detected_domains=detected_domains
            )

        # Verify - only high relevance result should be included
        assert result.num_citations == 1
        assert result.citations[0].relevance_score == 0.9

    def test_reranking_for_cybersecurity(
        self, rag_orchestrator, mock_vectordb, sample_search_results
    ):
        """Test that reranking is applied for cybersecurity queries."""
        # Setup
        detected_domains = [
            DomainDetection(domain="cybersecurity", confidence=0.9, keywords=[])
        ]

        mock_vectordb.search.return_value = sample_search_results

        # Mock reranker
        mock_reranker = Mock(spec=SecureBERTEmbedder)
        mock_reranker.is_loaded = False
        mock_reranker.load = Mock()
        mock_reranker.rerank = Mock(
            return_value=Mock(
                scores=[0.95, 0.85, 0.80],
                ranked_indices=[0, 1, 2],
                model_name="securebert",
                processing_time_ms=50.0,
            )
        )

        with patch(
            "src.rag.orchestrator.SecureBERTEmbedder", return_value=mock_reranker
        ):
            # Execute
            result = rag_orchestrator.retrieve(
                query="SQL injection prevention", detected_domains=detected_domains
            )

        # Verify
        assert result.reranked is True
        mock_reranker.load.assert_called_once()
        mock_reranker.rerank.assert_called_once()

    def test_no_reranking_for_non_cybersecurity(self, rag_orchestrator, mock_vectordb):
        """Test that reranking is NOT applied for non-cybersecurity queries."""
        # Setup
        detected_domains = [
            DomainDetection(domain="golang", confidence=0.85, keywords=[])
        ]

        mock_vectordb.search.return_value = [
            SearchResult(
                chunk_id="chunk_1",
                document_id="doc_1",
                content="Golang example",
                distance=0.15,
                metadata={},
                score=0.85,
            )
        ]

        # Execute
        result = rag_orchestrator.retrieve(
            query="Golang concurrency", detected_domains=detected_domains
        )

        # Verify
        assert result.reranked is False

    def test_citation_creation_from_search_results(
        self, rag_orchestrator, sample_search_results
    ):
        """Test creating citations from search results."""
        # Execute
        citations = rag_orchestrator._create_citations(
            sample_search_results, "cybersecurity"
        )

        # Verify
        assert len(citations) == 3
        assert citations[0].source_id == "doc_1"
        assert citations[0].title == "SQL Injection Guide"
        assert citations[0].has_code is True
        assert citations[0].domain == "cybersecurity"

    def test_prioritize_code_chunks(self, rag_orchestrator):
        """Test that code chunks are prioritized."""
        # Setup
        citations = [
            Citation(
                source_id="doc_1",
                title="No Code",
                chunk_content="Text only",
                relevance_score=0.9,
                domain="cybersecurity",
                has_code=False,
            ),
            Citation(
                source_id="doc_2",
                title="With Code",
                chunk_content="Code example",
                relevance_score=0.8,
                domain="cybersecurity",
                has_code=True,
            ),
        ]

        # Execute
        prioritized = rag_orchestrator._prioritize_code_chunks(citations)

        # Verify - code chunk should be first
        assert prioritized[0].has_code is True
        assert prioritized[1].has_code is False

    def test_format_context_for_llm(self, rag_orchestrator):
        """Test formatting context for LLM."""
        # Setup
        citations = [
            Citation(
                source_id="doc_1",
                title="Doc 1",
                chunk_content="Content 1",
                relevance_score=0.9,
                domain="cybersecurity",
            ),
            Citation(
                source_id="doc_2",
                title="Doc 2",
                chunk_content="Content 2",
                relevance_score=0.8,
                domain="cybersecurity",
            ),
        ]

        # Execute
        context = rag_orchestrator._format_context_for_llm(citations)

        # Verify
        assert "Retrieved Context:" in context
        assert "Citation 1" in context
        assert "Citation 2" in context
        assert "Doc 1" in context
        assert "Doc 2" in context
        assert "Content 1" in context
        assert "Content 2" in context
        assert "End of Retrieved Context" in context

    def test_format_context_respects_max_length(self, rag_orchestrator):
        """Test that context formatting respects max length."""
        # Setup - create many citations
        citations = [
            Citation(
                source_id=f"doc_{i}",
                title=f"Document {i}",
                chunk_content="A" * 1000,  # 1000 chars each
                relevance_score=0.9,
                domain="cybersecurity",
            )
            for i in range(20)
        ]

        # Set small max context length
        rag_orchestrator.config.max_context_length = 5000

        # Execute
        context = rag_orchestrator._format_context_for_llm(citations)

        # Verify - should not include all citations
        assert len(context) <= 5000 + 500  # Allow some overhead for formatting

    def test_multi_domain_retrieval(self, rag_orchestrator, mock_vectordb):
        """Test retrieving from multiple domains."""
        # Setup
        detected_domains = [
            DomainDetection(domain="cybersecurity", confidence=0.9, keywords=[]),
            DomainDetection(domain="python", confidence=0.8, keywords=[]),
        ]

        mock_vectordb.search.return_value = [
            SearchResult(
                chunk_id="chunk_1",
                document_id="doc_1",
                content="Content",
                distance=0.1,
                metadata={},
                score=0.9,
            )
        ]

        # Execute
        results = rag_orchestrator.retrieve_multi_domain(
            query="test query", detected_domains=detected_domains, top_k_per_domain=3
        )

        # Verify
        assert len(results) == 2
        assert "cybersecurity" in results
        assert "python" in results
        assert isinstance(results["cybersecurity"], RAGResult)
        assert isinstance(results["python"], RAGResult)

    def test_empty_search_results(self, rag_orchestrator, mock_vectordb):
        """Test handling of empty search results."""
        # Setup
        detected_domains = [
            DomainDetection(domain="cybersecurity", confidence=0.9, keywords=[])
        ]

        mock_vectordb.search.return_value = []

        # Execute
        result = rag_orchestrator.retrieve(
            query="test query", detected_domains=detected_domains
        )

        # Verify
        assert result.num_citations == 0
        assert result.context_for_llm == ""

    def test_error_handling_returns_empty_result(
        self, rag_orchestrator, mock_vectordb
    ):
        """Test that errors during retrieval return empty result."""
        # Setup
        detected_domains = [
            DomainDetection(domain="cybersecurity", confidence=0.9, keywords=[])
        ]

        mock_vectordb.search.side_effect = Exception("Database error")

        # Execute
        result = rag_orchestrator.retrieve(
            query="test query", detected_domains=detected_domains
        )

        # Verify - should return empty result, not raise exception
        assert result.num_citations == 0
        assert result.context_for_llm == ""

    def test_context_manager(self, mock_vectordb, mock_embedder_factory, rag_config):
        """Test RAG orchestrator as context manager."""
        with RAGOrchestrator(
            vectordb_manager=mock_vectordb,
            embedder_factory=mock_embedder_factory,
            config=rag_config,
        ) as orchestrator:
            assert orchestrator is not None

        # Verify cleanup was called
        mock_embedder_factory.clear_cache.assert_called()

    def test_unload_reranker(self, rag_orchestrator):
        """Test unloading reranker from memory."""
        # Setup - create mock reranker
        mock_reranker = Mock(spec=SecureBERTEmbedder)
        mock_reranker.is_loaded = True
        mock_reranker.unload = Mock()

        rag_orchestrator._reranker = mock_reranker

        # Execute
        rag_orchestrator.unload_reranker()

        # Verify
        mock_reranker.unload.assert_called_once()
        assert rag_orchestrator._reranker is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])



# ============================================================================
# Integration Tests - Real Reranker Behavior
# ============================================================================


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    "query,relevant_doc,irrelevant_doc,expected_topic",
    [
        (
            "How to prevent SQL injection attacks in Python?",
            "SQL injection is a code injection technique that exploits vulnerabilities in database queries. "
            "In Python, use parameterized queries with libraries like psycopg2 or SQLAlchemy. "
            "Example: cursor.execute('SELECT * FROM users WHERE id = %s', (user_id,)). "
            "Never concatenate user input directly into SQL strings.",
            "Network protocols like TCP/IP and UDP are fundamental to internet communication. "
            "Understanding packet routing and DNS resolution is essential for network administrators.",
            "SQL injection prevention"
        ),
        (
            "What are XSS attack vectors and how to mitigate them?",
            "Cross-Site Scripting (XSS) attacks inject malicious scripts into web pages. "
            "There are three types: reflected, stored, and DOM-based XSS. "
            "Mitigation strategies include input validation, output encoding, Content Security Policy (CSP), "
            "and using frameworks with built-in XSS protection like React or Angular.",
            "Buffer overflow vulnerabilities occur when programs write data beyond allocated memory boundaries. "
            "This can lead to arbitrary code execution. Use memory-safe languages or tools like AddressSanitizer.",
            "XSS attack mitigation"
        ),
        (
            "Explain buffer overflow exploits and prevention techniques",
            "Buffer overflow exploits write data beyond buffer boundaries to overwrite adjacent memory. "
            "Common in C/C++ due to lack of bounds checking. Prevention includes: using safe functions (strncpy vs strcpy), "
            "enabling stack canaries, ASLR (Address Space Layout Randomization), DEP (Data Execution Prevention), "
            "and using memory-safe languages like Rust.",
            "SQL injection attacks target database queries by inserting malicious SQL code. "
            "Use prepared statements and parameterized queries to prevent these attacks.",
            "Buffer overflow prevention"
        ),
    ],
    ids=["sql_injection", "xss_attacks", "buffer_overflow"]
)