"""
Data models for document processing.

This module contains all dataclasses used for document processing and chunking.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any


@dataclass
class CodeBlock:
    """Represents a code block extracted from a document."""
    language: str
    code: str
    start_line: int
    end_line: int
    context_before: str = ""
    context_after: str = ""


@dataclass
class DocumentChunk:
    """Represents a chunk of a processed document."""
    chunk_id: str
    document_id: str
    content: str
    chunk_index: int
    start_char: int
    end_char: int
    has_code: bool
    code_blocks: List[CodeBlock] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __len__(self) -> int:
        """Return the length of the chunk content."""
        return len(self.content)


@dataclass
class ProcessedDocument:
    """Represents a fully processed document ready for ingestion."""
    document_id: str
    source_path: Path
    document_type: str  # 'pdf', 'html', 'dataset'
    title: str
    domain: str  # 'cybersecurity', 'golang', 'networking', 'bash', 'python'
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    processed_at: datetime = field(default_factory=datetime.now)
    chunks: List[DocumentChunk] = field(default_factory=list)
    
    def __len__(self) -> int:
        """Return the length of the document content."""
        return len(self.content)


@dataclass
class IngestResult:
    """Result of document ingestion process."""
    success: bool
    documents_processed: int
    chunks_created: int
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    processing_time_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetConfig:
    """Configuration for HuggingFace dataset processing."""
    cache_dir: Path = field(default_factory=lambda: Path("./data/datasets_cache"))
    processed_dir: Path = field(default_factory=lambda: Path("./data/datasets_processed"))
    batch_size: int = 32
    max_samples_per_dataset: Optional[int] = None
    min_length: int = 50
    max_length: int = 8192
    remove_duplicates: bool = True
    sampling_strategy: str = "random"  # 'random', 'sequential', 'stratified'
    seed: int = 42
    
    def __post_init__(self):
        """Ensure directories exist."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class ChunkingConfig:
    """Configuration for document chunking."""
    chunk_size: int = 512  # tokens
    overlap: int = 50  # tokens
    respect_code_blocks: bool = True
    respect_paragraphs: bool = True
    min_chunk_size: int = 100
    max_chunk_size: int = 1024
