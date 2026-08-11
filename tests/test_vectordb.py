"""Unit tests for VectorDB Manager.

Tests the storage layer of the RAG pipeline, including:
- Collection initialization
- Batch processing of document chunks
- Filtered search capabilities
- Multi-domain support
- Memory management
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from typing import List

from src.document.vectordb import VectorDBManager, VectorDBConfig, SearchResult
from src.document.models import DocumentChunk, CodeBlock
from src.document.embeddings import EmbedderFactory


@pytest.fixture
def temp_db_dir():
    """Create a temporary directory for test database."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    # Cleanup
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def vectordb_config(temp_db_dir):
    """Create VectorDB configuration for testing."""
    return VectorDBConfig(
        persist_directory=temp_db_dir,
        batch_size=10,  # Small batch size for testing
        max_batch_size=20,
        enable_persistence=True,
        anonymized_telemetry=False,
    )


@pytest.fixture
def vectordb_manager(vectordb_config):
    """Create VectorDB Manager instance for testing."""
    manager = VectorDBManager(config=vectordb_config)
    yield manager
    manager.close()


@pytest.fixture
def sample_chunks() -> List[DocumentChunk]:
    """Create sample document chunks for testing."""
    chunks = []
    
    # Cybersecurity chunks
    for i in range(5):
        chunk = DocumentChunk(
            chunk_id=f"cyber_chunk_{i}",
            document_id="cyber_doc_1",
            content=f"SQL injection vulnerability example {i}. "
                    f"Always use parameterized queries to prevent SQL injection attacks.",
            chunk_index=i,
            start_char=i * 100,
            end_char=(i + 1) * 100,
            has_code=True,
            code_blocks=[
                CodeBlock(
                    language="python",
                    code=f"# Example {i}\nquery = 'SELECT * FROM users WHERE id = ?'",
                    start_line=1,
                    end_line=2,
                )
            ],
            metadata={"title": "SQL Injection Prevention", "priority": "high"},
        )
        chunks.append(chunk)
    
    # Golang chunks
    for i in range(5):
        chunk = DocumentChunk(
            chunk_id=f"golang_chunk_{i}",
            document_id="golang_doc_1",
            content=f"Golang concurrency pattern {i}. "
                    f"Use goroutines and channels for concurrent programming.",
            chunk_index=i,
            start_char=i * 100,
            end_char=(i + 1) * 100,
            has_code=True,
            code_blocks=[
                CodeBlock(
                    language="go",
                    code=f"// Example {i}\ngo func() {{\n    // concurrent work\n}}()",
                    start_line=1,
                    end_line=3,
                )
            ],
            metadata={"title": "Golang Concurrency", "difficulty": "intermediate"},
        )
        chunks.append(chunk)
    
    return chunks


class TestVectorDBManagerInitialization:
    """Tests for VectorDB Manager initialization."""

    def test_init_creates_collections(self, vectordb_manager):
        """Test that all domain collections are created on initialization."""
        expected_domains = ["cybersecurity", "golang", "python", "bash", "networking"]
        
        for domain in expected_domains:
            collection = vectordb_manager.get_collection(domain)
            assert collection is not None
            assert collection.count() == 0  # Should be empty initially

    def test_init_with_persistence(self, temp_db_dir):
        """Test that persistence directory is created."""
        config = VectorDBConfig(persist_directory=temp_db_dir, enable_persistence=True)
        manager = VectorDBManager(config=config)
        
        assert temp_db_dir.exists()
        assert temp_db_dir.is_dir()
        
        manager.close()

    def test_get_collection_invalid_domain(self, vectordb_manager):
        """Test that getting collection for invalid domain raises ValueError."""
        with pytest.raises(ValueError, match="Unsupported domain"):
            vectordb_manager.get_collection("invalid_domain")


class TestVectorDBManagerAddChunks:
    """Tests for adding chunks to collections."""

    def test_add_chunks_single_batch(self, vectordb_manager, sample_chunks):
        """Test adding chunks in a single batch."""
        # Add only cybersecurity chunks (5 chunks, batch size 10)
        cyber_chunks = [c for c in sample_chunks if c.document_id == "cyber_doc_1"]
        
        added = vectordb_manager.add_chunks(
            chunks=cyber_chunks,
            domain="cybersecurity",
            batch_size=10,
        )
        
        assert added == 5
        
        # Verify chunks were added
        collection = vectordb_manager.get_collection("cybersecurity")
        assert collection.count() == 5

    def test_add_chunks_multiple_batches(self, vectordb_manager):
        """Test adding chunks in multiple batches."""
        # Create 25 chunks (will be split into 3 batches with batch_size=10)
        chunks = []
        for i in range(25):
            chunk = DocumentChunk(
                chunk_id=f"chunk_{i}",
                document_id="test_doc",
                content=f"Test content {i}",
                chunk_index=i,
                start_char=i * 50,
                end_char=(i + 1) * 50,
                has_code=False,
                metadata={"batch_test": True},
            )
            chunks.append(chunk)
        
        added = vectordb_manager.add_chunks(
            chunks=chunks,
            domain="python",
            batch_size=10,
        )
        
        assert added == 25
        
        # Verify all chunks were added
        collection = vectordb_manager.get_collection("python")
        assert collection.count() == 25

    def test_add_chunks_with_metadata(self, vectordb_manager, sample_chunks):
        """Test that metadata is correctly stored with chunks."""
        cyber_chunks = [c for c in sample_chunks if c.document_id == "cyber_doc_1"]
        
        vectordb_manager.add_chunks(
            chunks=cyber_chunks,
            domain="cybersecurity",
        )
        
        # Retrieve and verify metadata
        collection = vectordb_manager.get_collection("cybersecurity")
        results = collection.get(limit=1, include=["metadatas"])
        
        assert len(results["metadatas"]) > 0
        metadata = results["metadatas"][0]
        
        assert metadata["document_id"] == "cyber_doc_1"
        assert metadata["domain"] == "cybersecurity"
        assert metadata["has_code"] is True
        assert metadata["title"] == "SQL Injection Prevention"

    def test_add_chunks_empty_list(self, vectordb_manager):
        """Test adding empty list of chunks."""
        added = vectordb_manager.add_chunks(
            chunks=[],
            domain="bash",
        )
        
        assert added == 0


class TestVectorDBManagerSearch:
    """Tests for searching in collections."""

    def test_search_returns_results(self, vectordb_manager, sample_chunks):
        """Test that search returns relevant results."""
        # Add chunks
        cyber_chunks = [c for c in sample_chunks if c.document_id == "cyber_doc_1"]
        vectordb_manager.add_chunks(chunks=cyber_chunks, domain="cybersecurity")
        
        # Search
        results = vectordb_manager.search(
            query="SQL injection prevention",
            domain="cybersecurity",
            top_k=3,
        )
        
        assert len(results) > 0
        assert len(results) <= 3
        assert all(isinstance(r, SearchResult) for r in results)

    def test_search_result_structure(self, vectordb_manager, sample_chunks):
        """Test that search results have correct structure."""
        cyber_chunks = [c for c in sample_chunks if c.document_id == "cyber_doc_1"]
        vectordb_manager.add_chunks(chunks=cyber_chunks, domain="cybersecurity")
        
        results = vectordb_manager.search(
            query="SQL injection",
            domain="cybersecurity",
            top_k=1,
        )
        
        assert len(results) > 0
        result = results[0]
        
        assert hasattr(result, "chunk_id")
        assert hasattr(result, "document_id")
        assert hasattr(result, "content")
        assert hasattr(result, "distance")
        assert hasattr(result, "score")
        assert hasattr(result, "metadata")
        
        assert result.document_id == "cyber_doc_1"
        assert "sql injection" in result.content.lower()

    def test_search_with_metadata_filter(self, vectordb_manager, sample_chunks):
        """Test searching with metadata filters."""
        cyber_chunks = [c for c in sample_chunks if c.document_id == "cyber_doc_1"]
        vectordb_manager.add_chunks(chunks=cyber_chunks, domain="cybersecurity")
        
        # Search with filter
        results = vectordb_manager.search(
            query="vulnerability",
            domain="cybersecurity",
            top_k=5,
            filter_metadata={"has_code": True},
        )
        
        assert len(results) > 0
        # All results should have has_code=True
        assert all(r.metadata.get("has_code") is True for r in results)

    def test_search_empty_collection(self, vectordb_manager):
        """Test searching in empty collection returns empty list."""
        results = vectordb_manager.search(
            query="test query",
            domain="networking",
            top_k=5,
        )
        
        assert len(results) == 0

    def test_search_respects_top_k(self, vectordb_manager, sample_chunks):
        """Test that search respects top_k parameter."""
        cyber_chunks = [c for c in sample_chunks if c.document_id == "cyber_doc_1"]
        vectordb_manager.add_chunks(chunks=cyber_chunks, domain="cybersecurity")
        
        # Search with different top_k values
        results_3 = vectordb_manager.search(
            query="SQL",
            domain="cybersecurity",
            top_k=3,
        )
        
        results_2 = vectordb_manager.search(
            query="SQL",
            domain="cybersecurity",
            top_k=2,
        )
        
        assert len(results_3) <= 3
        assert len(results_2) <= 2
        assert len(results_2) <= len(results_3)


class TestVectorDBManagerMultiDomain:
    """Tests for multi-domain operations."""

    def test_search_multi_domain(self, vectordb_manager, sample_chunks):
        """Test searching across multiple domains."""
        # Add chunks to different domains
        cyber_chunks = [c for c in sample_chunks if c.document_id == "cyber_doc_1"]
        golang_chunks = [c for c in sample_chunks if c.document_id == "golang_doc_1"]
        
        vectordb_manager.add_chunks(chunks=cyber_chunks, domain="cybersecurity")
        vectordb_manager.add_chunks(chunks=golang_chunks, domain="golang")
        
        # Search across both domains
        results = vectordb_manager.search_multi_domain(
            query="programming patterns",
            domains=["cybersecurity", "golang"],
            top_k_per_domain=3,
        )
        
        assert "cybersecurity" in results
        assert "golang" in results
        assert len(results["cybersecurity"]) <= 3
        assert len(results["golang"]) <= 3

    def test_add_chunks_different_domains(self, vectordb_manager, sample_chunks):
        """Test adding chunks to different domains."""
        cyber_chunks = [c for c in sample_chunks if c.document_id == "cyber_doc_1"]
        golang_chunks = [c for c in sample_chunks if c.document_id == "golang_doc_1"]
        
        # Add to different domains
        added_cyber = vectordb_manager.add_chunks(chunks=cyber_chunks, domain="cybersecurity")
        added_golang = vectordb_manager.add_chunks(chunks=golang_chunks, domain="golang")
        
        assert added_cyber == 5
        assert added_golang == 5
        
        # Verify isolation
        cyber_collection = vectordb_manager.get_collection("cybersecurity")
        golang_collection = vectordb_manager.get_collection("golang")
        
        assert cyber_collection.count() == 5
        assert golang_collection.count() == 5


class TestVectorDBManagerDeletion:
    """Tests for deletion operations."""

    def test_delete_chunks(self, vectordb_manager, sample_chunks):
        """Test deleting specific chunks."""
        cyber_chunks = [c for c in sample_chunks if c.document_id == "cyber_doc_1"]
        vectordb_manager.add_chunks(chunks=cyber_chunks, domain="cybersecurity")
        
        # Delete first two chunks
        chunk_ids = [cyber_chunks[0].chunk_id, cyber_chunks[1].chunk_id]
        deleted = vectordb_manager.delete_chunks(chunk_ids=chunk_ids, domain="cybersecurity")
        
        assert deleted == 2
        
        # Verify deletion
        collection = vectordb_manager.get_collection("cybersecurity")
        assert collection.count() == 3  # 5 - 2 = 3

    def test_delete_by_document(self, vectordb_manager, sample_chunks):
        """Test deleting all chunks for a document."""
        cyber_chunks = [c for c in sample_chunks if c.document_id == "cyber_doc_1"]
        vectordb_manager.add_chunks(chunks=cyber_chunks, domain="cybersecurity")
        
        # Delete all chunks for document
        deleted = vectordb_manager.delete_by_document(
            document_id="cyber_doc_1",
            domain="cybersecurity",
        )
        
        assert deleted == 5
        
        # Verify deletion
        collection = vectordb_manager.get_collection("cybersecurity")
        assert collection.count() == 0

    def test_delete_nonexistent_document(self, vectordb_manager):
        """Test deleting nonexistent document returns 0."""
        deleted = vectordb_manager.delete_by_document(
            document_id="nonexistent",
            domain="python",
        )
        
        assert deleted == 0


class TestVectorDBManagerStats:
    """Tests for statistics and monitoring."""

    def test_get_collection_stats(self, vectordb_manager, sample_chunks):
        """Test getting collection statistics."""
        cyber_chunks = [c for c in sample_chunks if c.document_id == "cyber_doc_1"]
        vectordb_manager.add_chunks(chunks=cyber_chunks, domain="cybersecurity")
        
        stats = vectordb_manager.get_collection_stats("cybersecurity")
        
        assert stats["domain"] == "cybersecurity"
        assert stats["total_chunks"] == 5
        assert stats["embedding_model"] == "securebert"
        assert stats["chunks_with_code"] > 0

    def test_get_all_stats(self, vectordb_manager, sample_chunks):
        """Test getting statistics for all collections."""
        # Add chunks to multiple domains
        cyber_chunks = [c for c in sample_chunks if c.document_id == "cyber_doc_1"]
        golang_chunks = [c for c in sample_chunks if c.document_id == "golang_doc_1"]
        
        vectordb_manager.add_chunks(chunks=cyber_chunks, domain="cybersecurity")
        vectordb_manager.add_chunks(chunks=golang_chunks, domain="golang")
        
        all_stats = vectordb_manager.get_all_stats()
        
        assert "cybersecurity" in all_stats
        assert "golang" in all_stats
        assert "python" in all_stats
        assert "bash" in all_stats
        assert "networking" in all_stats
        
        assert all_stats["cybersecurity"]["total_chunks"] == 5
        assert all_stats["golang"]["total_chunks"] == 5

    def test_clear_collection(self, vectordb_manager, sample_chunks):
        """Test clearing a collection."""
        cyber_chunks = [c for c in sample_chunks if c.document_id == "cyber_doc_1"]
        vectordb_manager.add_chunks(chunks=cyber_chunks, domain="cybersecurity")
        
        # Verify chunks were added
        collection = vectordb_manager.get_collection("cybersecurity")
        assert collection.count() == 5
        
        # Clear collection
        vectordb_manager.clear_collection("cybersecurity")
        
        # Verify collection is empty
        collection = vectordb_manager.get_collection("cybersecurity")
        assert collection.count() == 0


class TestVectorDBManagerMemoryManagement:
    """Tests for memory management and resource cleanup."""

    def test_context_manager(self, vectordb_config):
        """Test using VectorDBManager as context manager."""
        with VectorDBManager(config=vectordb_config) as manager:
            assert manager is not None
            collection = manager.get_collection("python")
            assert collection is not None
        
        # Manager should be closed after context

    def test_embedder_factory_integration(self, vectordb_manager):
        """Test that embedder factory is properly integrated."""
        assert vectordb_manager.embedder_factory is not None
        
        # Test creating embedder for each domain
        for domain in ["cybersecurity", "golang", "python", "bash", "networking"]:
            embedder_type = vectordb_manager.DOMAIN_EMBEDDINGS[domain]
            embedder = vectordb_manager.embedder_factory.create_embedder_by_type(
                embedder_type
            )
            assert embedder is not None


class TestVectorDBManagerEdgeCases:
    """Tests for edge cases and error handling."""

    def test_add_chunks_invalid_domain(self, vectordb_manager, sample_chunks):
        """Test adding chunks to invalid domain raises ValueError."""
        with pytest.raises(ValueError, match="Unsupported domain"):
            vectordb_manager.add_chunks(
                chunks=sample_chunks[:1],
                domain="invalid_domain",
            )

    def test_search_invalid_domain(self, vectordb_manager):
        """Test searching invalid domain raises ValueError."""
        with pytest.raises(ValueError, match="Unsupported domain"):
            vectordb_manager.search(
                query="test",
                domain="invalid_domain",
            )

    def test_large_batch_processing(self, vectordb_manager):
        """Test processing large number of chunks."""
        # Create 500 chunks
        chunks = []
        for i in range(500):
            chunk = DocumentChunk(
                chunk_id=f"large_chunk_{i}",
                document_id="large_doc",
                content=f"Large batch test content {i}",
                chunk_index=i,
                start_char=i * 50,
                end_char=(i + 1) * 50,
                has_code=False,
                metadata={"test": "large_batch"},
            )
            chunks.append(chunk)
        
        # Add with small batch size
        added = vectordb_manager.add_chunks(
            chunks=chunks,
            domain="bash",
            batch_size=50,
        )
        
        assert added == 500
        
        # Verify all were added
        collection = vectordb_manager.get_collection("bash")
        assert collection.count() == 500


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
