"""
Unit tests for dataset ingestion pipeline.

Tests the DatasetIngestor class and its integration with
DatasetProcessor and DocumentProcessor.
"""

import pytest
import logging
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from src.document.ingestion_pipeline import (
    DatasetIngestor,
    DomainIngestResult,
    DatasetIngestResult,
    DATASETS_CONFIG
)
from src.document.models import (
    ProcessedDocument,
    DocumentChunk,
    DatasetConfig,
    ChunkingConfig,
    CodeBlock
)


# Configure logging for tests
logging.basicConfig(level=logging.INFO)


class TestDatasetIngestor:
    """Test suite for DatasetIngestor class."""
    
    def test_initialization(self):
        """Test that DatasetIngestor initializes correctly."""
        ingestor = DatasetIngestor()
        
        assert ingestor.dataset_processor is not None
        assert ingestor.document_processor is not None
        assert ingestor.use_streaming is True
    
    def test_initialization_with_custom_config(self):
        """Test initialization with custom configurations."""
        dataset_config = DatasetConfig(
            cache_dir=Path("./test_cache"),
            max_samples_per_dataset=100
        )
        chunking_config = ChunkingConfig(
            chunk_size=256,
            overlap=25
        )
        
        ingestor = DatasetIngestor(
            dataset_config=dataset_config,
            chunking_config=chunking_config,
            use_streaming=False
        )
        
        assert ingestor.use_streaming is False
        assert ingestor.dataset_processor.config.max_samples_per_dataset == 100
        assert ingestor.document_processor.chunking_config.chunk_size == 256
    
    def test_datasets_config_structure(self):
        """Test that DATASETS_CONFIG has the correct structure."""
        expected_domains = ['cybersecurity', 'golang', 'python', 'bash', 'networking']
        
        assert set(DATASETS_CONFIG.keys()) == set(expected_domains)
        
        # Check that each domain has datasets
        for domain, datasets in DATASETS_CONFIG.items():
            assert len(datasets) > 0, f"Domain {domain} has no datasets"
            
            # Check dataset entries are strings or tuples
            for entry in datasets:
                assert isinstance(entry, (str, tuple)), \
                    f"Invalid dataset entry in {domain}: {entry}"
                
                if isinstance(entry, tuple):
                    assert len(entry) == 2, \
                        f"Tuple entry must have 2 elements: {entry}"
                    assert isinstance(entry[0], str), \
                        f"First element must be string: {entry}"
                    assert isinstance(entry[1], dict), \
                        f"Second element must be dict: {entry}"
    
    def test_ingest_domain_invalid_domain(self):
        """Test that ingest_domain raises error for invalid domain."""
        ingestor = DatasetIngestor()
        
        with pytest.raises(ValueError, match="Unknown domain"):
            ingestor.ingest_domain('invalid_domain')
    
    @patch('src.document.ingestion_pipeline.DatasetProcessor.process_huggingface_dataset')
    @patch('src.document.ingestion_pipeline.DocumentProcessor.chunk_document')
    def test_ingest_single_dataset_success(
        self,
        mock_chunk_document,
        mock_process_dataset
    ):
        """Test successful ingestion of a single dataset."""
        # Mock dataset processing
        mock_doc = ProcessedDocument(
            document_id="test_doc_1",
            source_path=Path("test_dataset"),
            document_type="dataset",
            title="Test Document",
            domain="python",
            content="This is test content for Python security."
        )
        mock_process_dataset.return_value = [mock_doc]
        
        # Mock chunking
        mock_chunk = DocumentChunk(
            chunk_id="test_doc_1_chunk_0",
            document_id="test_doc_1",
            content="This is test content",
            chunk_index=0,
            start_char=0,
            end_char=20,
            has_code=False,
            code_blocks=[],
            metadata={"domain": "python"}
        )
        mock_chunk_document.return_value = [mock_chunk]
        
        # Create ingestor and process
        ingestor = DatasetIngestor()
        result = ingestor._ingest_single_dataset(
            dataset_name="test/dataset",
            domain="python",
            max_samples=10
        )
        
        # Verify result
        assert result.success is True
        assert result.num_documents == 1
        assert result.num_chunks == 1
        assert result.domain == "python"
        assert result.error is None
        
        # Verify chunks are in metadata
        assert 'chunks' in result.metadata
        assert len(result.metadata['chunks']) == 1
    
    @patch('src.document.ingestion_pipeline.DatasetProcessor.process_huggingface_dataset')
    def test_ingest_single_dataset_no_documents(self, mock_process_dataset):
        """Test handling of dataset with no documents."""
        mock_process_dataset.return_value = []
        
        ingestor = DatasetIngestor()
        result = ingestor._ingest_single_dataset(
            dataset_name="test/empty_dataset",
            domain="python"
        )
        
        assert result.success is False
        assert result.num_documents == 0
        assert result.num_chunks == 0
        assert "No documents extracted" in result.error
    
    @patch('src.document.ingestion_pipeline.DatasetProcessor.process_huggingface_dataset')
    def test_ingest_single_dataset_exception(self, mock_process_dataset):
        """Test handling of exceptions during dataset processing."""
        mock_process_dataset.side_effect = Exception("Test error")
        
        ingestor = DatasetIngestor()
        result = ingestor._ingest_single_dataset(
            dataset_name="test/failing_dataset",
            domain="python"
        )
        
        assert result.success is False
        assert result.num_documents == 0
        assert result.num_chunks == 0
        assert "Test error" in result.error
    
    @patch('src.document.ingestion_pipeline.DatasetIngestor._ingest_single_dataset')
    def test_ingest_domain_with_multiple_datasets(self, mock_ingest_single):
        """Test ingesting a domain with multiple datasets."""
        # Mock successful results for each dataset
        mock_result_1 = DatasetIngestResult(
            dataset_name="dataset1",
            domain="python",
            num_documents=5,
            num_chunks=10,
            processing_time=1.0,
            success=True
        )
        mock_result_1.metadata = {
            'chunks': [Mock(spec=DocumentChunk) for _ in range(10)]
        }
        
        mock_result_2 = DatasetIngestResult(
            dataset_name="dataset2",
            domain="python",
            num_documents=3,
            num_chunks=6,
            processing_time=0.5,
            success=True
        )
        mock_result_2.metadata = {
            'chunks': [Mock(spec=DocumentChunk) for _ in range(6)]
        }
        
        mock_ingest_single.side_effect = [mock_result_1, mock_result_2]
        
        # Temporarily override DATASETS_CONFIG for this test
        with patch.dict('src.document.ingestion_pipeline.DATASETS_CONFIG', 
                       {'python': ['dataset1', 'dataset2']}):
            ingestor = DatasetIngestor()
            result = ingestor.ingest_domain('python')
        
        assert result.domain == "python"
        assert len(result.chunks) == 16  # 10 + 6
        assert result.metadata['num_datasets'] == 2
        assert result.metadata['successful_datasets'] == 2
        assert result.metadata['num_documents'] == 8  # 5 + 3
    
    @patch('src.document.ingestion_pipeline.DatasetIngestor._ingest_single_dataset')
    def test_ingest_domain_with_failures(self, mock_ingest_single):
        """Test that domain ingestion continues after dataset failures."""
        # First dataset succeeds, second fails
        mock_result_1 = DatasetIngestResult(
            dataset_name="dataset1",
            domain="bash",
            num_documents=5,
            num_chunks=10,
            processing_time=1.0,
            success=True
        )
        mock_result_1.metadata = {
            'chunks': [Mock(spec=DocumentChunk) for _ in range(10)]
        }
        
        mock_result_2 = DatasetIngestResult(
            dataset_name="dataset2",
            domain="bash",
            num_documents=0,
            num_chunks=0,
            processing_time=0.5,
            success=False,
            error="Test error"
        )
        mock_result_2.metadata = {'chunks': []}
        
        mock_ingest_single.side_effect = [mock_result_1, mock_result_2]
        
        with patch.dict('src.document.ingestion_pipeline.DATASETS_CONFIG',
                       {'bash': ['dataset1', 'dataset2']}):
            ingestor = DatasetIngestor()
            result = ingestor.ingest_domain('bash')
        
        # Should still succeed with partial results
        assert result.domain == "bash"
        assert len(result.chunks) == 10  # Only from successful dataset
        assert result.metadata['successful_datasets'] == 1
        assert result.metadata['failed_datasets'] == 1
    
    def test_get_ingestion_summary(self):
        """Test generation of ingestion summary statistics."""
        # Create mock results
        result1 = DomainIngestResult(
            domain="python",
            chunks=[Mock(spec=DocumentChunk) for _ in range(10)],
            metadata={
                'num_datasets': 2,
                'num_documents': 5,
                'processing_time': 2.0
            }
        )
        
        result2 = DomainIngestResult(
            domain="bash",
            chunks=[Mock(spec=DocumentChunk) for _ in range(15)],
            metadata={
                'num_datasets': 3,
                'num_documents': 8,
                'processing_time': 3.0
            }
        )
        
        results = {
            'python': result1,
            'bash': result2
        }
        
        ingestor = DatasetIngestor()
        summary = ingestor.get_ingestion_summary(results)
        
        assert summary['total_domains'] == 2
        assert summary['successful_domains'] == 2
        assert summary['total_datasets'] == 5
        assert summary['total_documents'] == 13
        assert summary['total_chunks'] == 25
        assert summary['total_processing_time'] == 5.0
        assert summary['chunks_by_domain']['python'] == 10
        assert summary['chunks_by_domain']['bash'] == 15
    
    def test_dataset_ingest_result_repr(self):
        """Test string representation of DatasetIngestResult."""
        result = DatasetIngestResult(
            dataset_name="test/dataset",
            domain="python",
            num_documents=10,
            num_chunks=20,
            processing_time=1.5,
            success=True
        )
        
        repr_str = repr(result)
        assert "test/dataset" in repr_str
        assert "python" in repr_str
        assert "docs=10" in repr_str
        assert "chunks=20" in repr_str
        assert "SUCCESS" in repr_str
    
    def test_domain_ingest_result_repr(self):
        """Test string representation of DomainIngestResult."""
        result = DomainIngestResult(
            domain="cybersecurity",
            chunks=[Mock(spec=DocumentChunk) for _ in range(50)],
            metadata={'num_datasets': 5}
        )
        
        repr_str = repr(result)
        assert "cybersecurity" in repr_str
        assert "num_chunks=50" in repr_str
        assert "datasets=5" in repr_str


class TestDatasetConfig:
    """Test dataset configuration structure."""
    
    def test_golang_dataset_has_limit(self):
        """Test that golang-coder dataset has 20K sample limit."""
        golang_datasets = DATASETS_CONFIG['golang']
        
        # Find the smcleod/golang-coder entry
        golang_coder_entry = None
        for entry in golang_datasets:
            if isinstance(entry, tuple) and 'golang-coder' in entry[0]:
                golang_coder_entry = entry
                break
        
        assert golang_coder_entry is not None, \
            "smcleod/golang-coder not found in golang datasets"
        
        dataset_name, config = golang_coder_entry
        assert 'max_samples' in config, \
            "max_samples not specified for golang-coder"
        assert config['max_samples'] == 20000, \
            f"Expected 20000 samples, got {config['max_samples']}"
    
    def test_all_domains_have_datasets(self):
        """Test that all expected domains have datasets configured."""
        expected_domains = ['cybersecurity', 'golang', 'python', 'bash', 'networking']
        
        for domain in expected_domains:
            assert domain in DATASETS_CONFIG, \
                f"Domain {domain} not in DATASETS_CONFIG"
            assert len(DATASETS_CONFIG[domain]) > 0, \
                f"Domain {domain} has no datasets"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
