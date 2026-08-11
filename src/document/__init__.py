"""
Document processing module.

This module handles document ingestion, parsing, and chunking for the RAG system.
"""

from src.document.processor import DocumentProcessor, DatasetProcessor
from src.document.models import (
    ProcessedDocument,
    DocumentChunk,
    CodeBlock,
    IngestResult,
    DatasetConfig
)
from src.document.ingestion_pipeline import (
    DatasetIngestor,
    DomainIngestResult,
    DatasetIngestResult,
    DATASETS_CONFIG
)
from src.document.embeddings import (
    BaseEmbedder,
    SecureBERTEmbedder,
    QwenShellEmbedder,
    NomicEmbedder,
    EmbedderFactory,
    EmbeddingResult,
    RerankResult,
)
from src.document.vectordb import (
    VectorDBManager,
    VectorDBConfig,
    SearchResult,
)

__all__ = [
    'DocumentProcessor',
    'DatasetProcessor',
    'ProcessedDocument',
    'DocumentChunk',
    'CodeBlock',
    'IngestResult',
    'DatasetConfig',
    'DatasetIngestor',
    'DomainIngestResult',
    'DatasetIngestResult',
    'DATASETS_CONFIG',
    'BaseEmbedder',
    'SecureBERTEmbedder',
    'QwenShellEmbedder',
    'NomicEmbedder',
    'EmbedderFactory',
    'EmbeddingResult',
    'RerankResult',
    'VectorDBManager',
    'VectorDBConfig',
    'SearchResult',
]
