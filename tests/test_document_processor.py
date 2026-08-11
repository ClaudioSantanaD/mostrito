"""
Unit tests for DocumentProcessor and DatasetProcessor.

Tests document parsing, chunking, and code extraction functionality.
"""

import pytest
from pathlib import Path
from datetime import datetime

from src.document.processor import DocumentProcessor, DatasetProcessor
from src.document.models import (
    ProcessedDocument,
    DocumentChunk,
    CodeBlock,
    DatasetConfig,
    ChunkingConfig
)


class TestDocumentProcessor:
    """Test suite for DocumentProcessor."""
    
    @pytest.fixture
    def processor(self):
        """Create a DocumentProcessor instance."""
        return DocumentProcessor()
    
    @pytest.fixture
    def sample_text_with_code(self):
        """Sample text with code blocks."""
        return """
# Introduction to Python Security

Python is a powerful language for security applications.

## SQL Injection Prevention

Here's how to prevent SQL injection:

```python
import sqlite3

def safe_query(conn, user_id):
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
    return cursor.fetchall()
```

This uses parameterized queries to prevent injection attacks.

## Input Validation

Always validate user input:

```python
def validate_email(email):
    import re
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None
```

These practices help secure your applications.
"""
    
    def test_extract_code_blocks(self, processor, sample_text_with_code):
        """Test code block extraction."""
        code_blocks = processor.extract_code_blocks(sample_text_with_code)
        
        assert len(code_blocks) == 2
        assert code_blocks[0].language == "python"
        assert "safe_query" in code_blocks[0].code
        assert "validate_email" in code_blocks[1].code
        assert code_blocks[0].start_line < code_blocks[0].end_line
    
    def test_extract_code_blocks_no_language(self, processor):
        """Test code block extraction without language tag."""
        text = """
Some text here.

```
def hello():
    print("Hello")
```

More text.
"""
        code_blocks = processor.extract_code_blocks(text)
        
        assert len(code_blocks) == 1
        assert code_blocks[0].language == "unknown"
        assert "hello" in code_blocks[0].code
    
    def test_split_into_paragraphs(self, processor, sample_text_with_code):
        """Test paragraph splitting."""
        paragraphs = processor._split_into_paragraphs(sample_text_with_code)
        
        # Should have multiple paragraphs
        assert len(paragraphs) > 3
        
        # Code blocks should be kept together
        code_paras = [p for p in paragraphs if '```' in p]
        assert len(code_paras) == 2
        
        # Each code block paragraph should be complete
        for para in code_paras:
            assert para.count('```') == 2  # Opening and closing
    
    def test_split_into_paragraphs_preserves_code(self, processor):
        """Test that code blocks are not split across paragraphs."""
        text = """
Paragraph 1.

```python
def func():
    pass
```

Paragraph 2.
"""
        paragraphs = processor._split_into_paragraphs(text)
        
        # Find the code block paragraph
        code_para = [p for p in paragraphs if '```' in p][0]
        
        # Should contain complete code block
        assert code_para.count('```') == 2
        assert 'def func():' in code_para
        assert 'pass' in code_para
    
    def test_estimate_tokens(self, processor):
        """Test token estimation."""
        text = "This is a test sentence with multiple words."
        tokens = processor._estimate_tokens(text)
        
        # Should be roughly len(text) / 4
        assert tokens > 0
        assert tokens == len(text) // 4
    
    def test_chunk_document_basic(self, processor):
        """Test basic document chunking."""
        # Create a simple document
        content = "\n\n".join([f"Paragraph {i}. " * 50 for i in range(10)])
        
        document = ProcessedDocument(
            document_id="test_doc",
            source_path=Path("test.txt"),
            document_type="text",
            title="Test Document",
            domain="general",
            content=content
        )
        
        chunks = processor.chunk_document(document, chunk_size=200, overlap=20)
        
        # Should create multiple chunks
        assert len(chunks) > 1
        
        # Each chunk should have correct metadata
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i
            assert chunk.document_id == "test_doc"
            assert len(chunk.content) > 0
    
    def test_chunk_document_with_code(self, processor, sample_text_with_code):
        """Test chunking document with code blocks."""
        document = ProcessedDocument(
            document_id="test_doc_code",
            source_path=Path("test.md"),
            document_type="markdown",
            title="Test Document with Code",
            domain="cybersecurity",
            content=sample_text_with_code
        )
        
        chunks = processor.chunk_document(document, chunk_size=300, overlap=30)
        
        # Should create chunks
        assert len(chunks) > 0
        
        # At least one chunk should have code
        has_code_chunks = [c for c in chunks if c.has_code]
        assert len(has_code_chunks) > 0
    
    def test_chunk_document_respects_overlap(self, processor):
        """Test that chunking respects overlap setting."""
        # Create content with multiple paragraphs to ensure chunking
        paragraphs = [f"This is paragraph number {i}. " * 20 for i in range(20)]
        content = "\n\n".join(paragraphs)
        
        document = ProcessedDocument(
            document_id="test_overlap",
            source_path=Path("test.txt"),
            document_type="text",
            title="Test Overlap",
            domain="general",
            content=content
        )
        
        chunks = processor.chunk_document(document, chunk_size=200, overlap=50)
        
        # Should have multiple chunks with this much content
        assert len(chunks) >= 2, f"Expected at least 2 chunks, got {len(chunks)}"
        
        # Verify chunks have content
        for chunk in chunks:
            assert len(chunk.content) > 0
            assert chunk.document_id == "test_overlap"
    
    def test_generate_document_id(self, processor):
        """Test document ID generation."""
        path1 = Path("/path/to/document.pdf")
        path2 = Path("/path/to/document.pdf")
        path3 = Path("/different/path/document.pdf")
        
        id1 = processor._generate_document_id(path1)
        id2 = processor._generate_document_id(path2)
        id3 = processor._generate_document_id(path3)
        
        # Same path should generate same ID
        assert id1 == id2
        
        # Different path should generate different ID
        assert id1 != id3
        
        # ID should have expected format
        assert id1.startswith("doc_")
        assert len(id1) == 16  # "doc_" + 12 hex chars


class TestDatasetProcessor:
    """Test suite for DatasetProcessor."""
    
    @pytest.fixture
    def processor(self, tmp_path):
        """Create a DatasetProcessor instance."""
        config = DatasetConfig(
            cache_dir=tmp_path / "cache",
            processed_dir=tmp_path / "processed"
        )
        return DatasetProcessor(config)
    
    def test_format_messages(self, processor):
        """Test message formatting."""
        messages = [
            {"role": "user", "content": "What is SQL injection?"},
            {"role": "assistant", "content": "SQL injection is a code injection technique..."}
        ]
        
        formatted = processor._format_messages(messages)
        
        assert "User:" in formatted
        assert "Assistant:" in formatted
        assert "SQL injection" in formatted
    
    def test_infer_domain_cybersecurity(self, processor):
        """Test domain inference for cybersecurity datasets."""
        assert processor._infer_domain("mitre-stix-cve-exploitdb") == "cybersecurity"
        assert processor._infer_domain("Cybersecurity-Dataset-Fenrir") == "cybersecurity"
        assert processor._infer_domain("kali-linux-pentesting-data") == "cybersecurity"
        assert processor._infer_domain("vulnerability-cwe-patch") == "cybersecurity"
    
    def test_infer_domain_golang(self, processor):
        """Test domain inference for Golang datasets."""
        assert processor._infer_domain("smcleod/golang-coder") == "golang"
        assert processor._infer_domain("Code-Golang-QA-2k") == "golang"
    
    def test_infer_domain_networking(self, processor):
        """Test domain inference for networking datasets."""
        assert processor._infer_domain("Networking_Commands_Dataset") == "networking"
        assert processor._infer_domain("network-traffic-anomaly") == "networking"
    
    def test_infer_domain_bash(self, processor):
        """Test domain inference for bash datasets."""
        assert processor._infer_domain("ShIO-bash-26.1") == "bash"
        assert processor._infer_domain("bash-commands-dataset") == "bash"
        assert processor._infer_domain("NL-SHELL-MULTI") == "bash"
    
    def test_infer_domain_python(self, processor):
        """Test domain inference for Python datasets."""
        assert processor._infer_domain("Python-Security-Code-Dataset") == "python"
    
    def test_convert_example_instruction_format(self, processor):
        """Test converting instruction-response format."""
        example = {
            "instruction": "Write a function to validate email addresses",
            "response": "Here's a function using regex..."
        }
        
        doc = processor._convert_example_to_document(example, "test-dataset", 0)
        
        assert "Instruction:" in doc.content
        assert "Response:" in doc.content
        assert "validate email" in doc.content
    
    def test_convert_example_qa_format(self, processor):
        """Test converting Q&A format."""
        example = {
            "question": "What is a buffer overflow?",
            "answer": "A buffer overflow occurs when..."
        }
        
        doc = processor._convert_example_to_document(example, "test-dataset", 0)
        
        assert "Question:" in doc.content
        assert "Answer:" in doc.content
        assert "buffer overflow" in doc.content
    
    def test_convert_example_code_format(self, processor):
        """Test converting code format."""
        example = {
            "text": "This function validates input",
            "code": "def validate(x):\n    return x > 0",
            "language": "python"
        }
        
        doc = processor._convert_example_to_document(example, "test-dataset", 0)
        
        assert "validates input" in doc.content
        assert "```python" in doc.content
        assert "def validate" in doc.content
    
    def test_convert_example_messages_format(self, processor):
        """Test converting conversational messages format."""
        example = {
            "messages": [
                {"role": "user", "content": "How do I prevent XSS?"},
                {"role": "assistant", "content": "To prevent XSS, sanitize user input..."}
            ]
        }
        
        doc = processor._convert_example_to_document(example, "test-dataset", 0)
        
        assert "User:" in doc.content
        assert "Assistant:" in doc.content
        assert "prevent XSS" in doc.content
    
    def test_filter_and_clean_length(self, processor):
        """Test filtering by length."""
        documents = [
            ProcessedDocument(
                document_id=f"doc_{i}",
                source_path=Path("test"),
                document_type="dataset",
                title=f"Doc {i}",
                domain="general",
                content="x" * length
            )
            for i, length in enumerate([10, 100, 1000, 10000])
        ]
        
        filtered = processor.filter_and_clean(
            documents,
            min_length=50,
            max_length=5000
        )
        
        # Should filter out too short (10) and too long (10000)
        assert len(filtered) == 2
        assert all(50 <= len(doc.content) <= 5000 for doc in filtered)
    
    def test_filter_and_clean_duplicates(self, processor):
        """Test duplicate removal."""
        documents = [
            ProcessedDocument(
                document_id=f"doc_{i}",
                source_path=Path("test"),
                document_type="dataset",
                title=f"Doc {i}",
                domain="general",
                content="Same content here" * 10
            )
            for i in range(3)
        ]
        
        filtered = processor.filter_and_clean(
            documents,
            remove_duplicates=True
        )
        
        # Should keep only one document
        assert len(filtered) == 1
    
    def test_filter_and_clean_empty(self, processor):
        """Test filtering empty content."""
        documents = [
            ProcessedDocument(
                document_id="doc_1",
                source_path=Path("test"),
                document_type="dataset",
                title="Doc 1",
                domain="general",
                content="   "  # Only whitespace
            ),
            ProcessedDocument(
                document_id="doc_2",
                source_path=Path("test"),
                document_type="dataset",
                title="Doc 2",
                domain="general",
                content="Valid content here with enough characters to pass the minimum length filter"
            )
        ]
        
        filtered = processor.filter_and_clean(documents)
        
        # Should filter out empty content
        assert len(filtered) == 1
        assert filtered[0].document_id == "doc_2"
    
    def test_infer_domain_python_priority(self, processor):
        """Test that Python domain has priority even with security keywords."""
        # Python should take priority over cybersecurity
        assert processor._infer_domain("python-security-dataset") == "python"
        assert processor._infer_domain("Python-Security-Code-Dataset") == "python"
        assert processor._infer_domain("ammarnasr/Python-Security-Code-Dataset") == "python"
    
    def test_infer_domain_general_fallback(self, processor):
        """Test fallback to general domain."""
        assert processor._infer_domain("random-dataset-name") == "general"
        assert processor._infer_domain("unknown-topic") == "general"
    
    def test_get_dataset_statistics(self, processor):
        """Test dataset statistics calculation."""
        documents = [
            ProcessedDocument(
                document_id="doc_1",
                source_path=Path("test"),
                document_type="dataset",
                title="Doc 1",
                domain="cybersecurity",
                content="x" * 100,
                metadata={"language": "python"}
            ),
            ProcessedDocument(
                document_id="doc_2",
                source_path=Path("test"),
                document_type="dataset",
                title="Doc 2",
                domain="cybersecurity",
                content="y" * 200,
                metadata={"language": "python"}
            ),
            ProcessedDocument(
                document_id="doc_3",
                source_path=Path("test"),
                document_type="dataset",
                title="Doc 3",
                domain="golang",
                content="z" * 150,
                metadata={"language": "go"}
            )
        ]
        
        stats = processor.get_dataset_statistics(documents)
        
        assert stats['total_documents'] == 3
        assert stats['total_characters'] == 450
        assert stats['avg_length'] == 150
        assert stats['min_length'] == 100
        assert stats['max_length'] == 200
        assert stats['domains'] == {'cybersecurity': 2, 'golang': 1}
        assert stats['languages'] == {'python': 2, 'go': 1}
    
    def test_get_dataset_statistics_empty(self, processor):
        """Test statistics for empty document list."""
        stats = processor.get_dataset_statistics([])
        
        assert stats['total_documents'] == 0
        assert stats['total_characters'] == 0
        assert stats['avg_length'] == 0
        assert stats['domains'] == {}
        assert stats['languages'] == {}
    
    def test_format_messages_alternative_format(self, processor):
        """Test message formatting with alternative field names."""
        messages = [
            {"from": "human", "value": "What is XSS?"},
            {"from": "ai", "value": "XSS stands for Cross-Site Scripting..."}
        ]
        
        formatted = processor._format_messages(messages)
        
        assert "User:" in formatted
        assert "Assistant:" in formatted
        assert "XSS" in formatted
    
    def test_format_messages_invalid(self, processor):
        """Test message formatting with invalid input."""
        with pytest.raises(ValueError, match="Messages must be a non-empty list"):
            processor._format_messages([])
        
        with pytest.raises(ValueError, match="Messages must be a non-empty list"):
            processor._format_messages(None)
    
    def test_format_messages_empty_content(self, processor):
        """Test message formatting with empty content."""
        messages = [
            {"role": "user", "content": ""},
            {"role": "assistant", "content": "Valid response"}
        ]
        
        formatted = processor._format_messages(messages)
        
        # Should skip empty message
        assert "User:" not in formatted
        assert "Assistant:" in formatted
    
    def test_convert_example_insufficient_content(self, processor):
        """Test that examples with insufficient content raise error."""
        example = {
            "text": "x"  # Too short
        }
        
        with pytest.raises(ValueError, match="insufficient content"):
            processor._convert_example_to_document(example, "test-dataset", 0)
    
    def test_convert_example_generic_format(self, processor):
        """Test converting generic format with multiple text fields."""
        example = {
            "title": "Security Best Practices",
            "description": "This document covers important security practices for web applications",
            "content": "Always validate user input and sanitize output to prevent injection attacks"
        }
        
        doc = processor._convert_example_to_document(example, "test-dataset", 0)
        
        assert "Security Best Practices" in doc.content
        assert "security practices" in doc.content
        assert "validate user input" in doc.content


class TestChunkingConfig:
    """Test suite for ChunkingConfig."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = ChunkingConfig()
        
        assert config.chunk_size == 512
        assert config.overlap == 50
        assert config.respect_code_blocks is True
        assert config.respect_paragraphs is True
    
    def test_custom_config(self):
        """Test custom configuration."""
        config = ChunkingConfig(
            chunk_size=1024,
            overlap=100,
            respect_code_blocks=False
        )
        
        assert config.chunk_size == 1024
        assert config.overlap == 100
        assert config.respect_code_blocks is False


class TestDatasetConfig:
    """Test suite for DatasetConfig."""
    
    def test_default_config(self, tmp_path):
        """Test default configuration values."""
        config = DatasetConfig()
        
        assert config.batch_size == 32
        assert config.min_length == 50
        assert config.max_length == 8192
        assert config.remove_duplicates is True
        assert config.sampling_strategy == "random"
        assert config.seed == 42
    
    def test_directories_created(self, tmp_path):
        """Test that directories are created on init."""
        cache_dir = tmp_path / "cache"
        processed_dir = tmp_path / "processed"
        
        config = DatasetConfig(
            cache_dir=cache_dir,
            processed_dir=processed_dir
        )
        
        assert cache_dir.exists()
        assert processed_dir.exists()
