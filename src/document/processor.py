"""
Document processor for PDF, HTML, and HuggingFace datasets.

This module implements document parsing, chunking, and code extraction
for the RAG system.
"""

import re
import hashlib
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime

from unstructured.partition.pdf import partition_pdf
from unstructured.partition.html import partition_html
from datasets import load_dataset

from src.document.models import (
    ProcessedDocument,
    DocumentChunk,
    CodeBlock,
    IngestResult,
    DatasetConfig,
    ChunkingConfig
)

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """
    Processes technical documentation (PDF, HTML) for RAG ingestion.
    
    Handles:
    - PDF parsing using Unstructured.io
    - HTML parsing with code block preservation
    - Semantic chunking (512 tokens, 50 overlap)
    - Code block extraction and preservation
    """
    
    def __init__(self, chunking_config: Optional[ChunkingConfig] = None):
        """
        Initialize the document processor.
        
        Args:
            chunking_config: Configuration for document chunking
        """
        self.chunking_config = chunking_config or ChunkingConfig()
        self.code_block_pattern = re.compile(
            r'```([a-zA-Z0-9_+\-#]*)[ \t]*\n(.*?)```',
            re.DOTALL | re.MULTILINE
        )
        logger.info("DocumentProcessor initialized")
    
    def process_pdf(self, pdf_path: Path) -> ProcessedDocument:
        """
        Process a PDF file and extract text content.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            ProcessedDocument with extracted content
            
        Raises:
            FileNotFoundError: If PDF file doesn't exist
            ValueError: If PDF parsing fails
        """
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        logger.info(f"Processing PDF: {pdf_path}")
        
        try:
            # Use Unstructured.io to parse PDF
            elements = partition_pdf(
                filename=str(pdf_path),
                strategy="auto",  # auto, fast, hi_res
                include_page_breaks=True,
                infer_table_structure=True
            )
            
            # Extract text from elements
            content_parts = []
            for element in elements:
                text = str(element)
                if text.strip():
                    content_parts.append(text)
            
            content = "\n\n".join(content_parts)
            
            # Generate document ID
            doc_id = self._generate_document_id(pdf_path)
            
            # Create processed document
            document = ProcessedDocument(
                document_id=doc_id,
                source_path=pdf_path,
                document_type="pdf",
                title=pdf_path.stem,
                domain="general",  # Will be inferred later
                content=content,
                metadata={
                    "file_size": pdf_path.stat().st_size,
                    "num_elements": len(elements),
                    "source_type": "pdf"
                },
                processed_at=datetime.now()
            )
            
            logger.info(f"Successfully processed PDF: {pdf_path} ({len(content)} chars)")
            return document
            
        except Exception as e:
            logger.error(f"Error processing PDF {pdf_path}: {e}")
            raise ValueError(f"Failed to process PDF: {e}")
    
    def process_html(self, html_path: Path) -> ProcessedDocument:
        """
        Process an HTML file and extract text content.
        
        Args:
            html_path: Path to the HTML file
            
        Returns:
            ProcessedDocument with extracted content
            
        Raises:
            FileNotFoundError: If HTML file doesn't exist
            ValueError: If HTML parsing fails
        """
        if not html_path.exists():
            raise FileNotFoundError(f"HTML file not found: {html_path}")
        
        logger.info(f"Processing HTML: {html_path}")
        
        try:
            # Use Unstructured.io to parse HTML
            elements = partition_html(
                filename=str(html_path),
                include_page_breaks=False
            )
            
            # Extract text from elements, preserving code blocks
            content_parts = []
            for element in elements:
                text = str(element)
                if text.strip():
                    content_parts.append(text)
            
            content = "\n\n".join(content_parts)
            
            # Generate document ID
            doc_id = self._generate_document_id(html_path)
            
            # Create processed document
            document = ProcessedDocument(
                document_id=doc_id,
                source_path=html_path,
                document_type="html",
                title=html_path.stem,
                domain="general",  # Will be inferred later
                content=content,
                metadata={
                    "file_size": html_path.stat().st_size,
                    "num_elements": len(elements),
                    "source_type": "html"
                },
                processed_at=datetime.now()
            )
            
            logger.info(f"Successfully processed HTML: {html_path} ({len(content)} chars)")
            return document
            
        except Exception as e:
            logger.error(f"Error processing HTML {html_path}: {e}")
            raise ValueError(f"Failed to process HTML: {e}")
    
    def chunk_document(
        self,
        document: ProcessedDocument,
        chunk_size: Optional[int] = None,
        overlap: Optional[int] = None
    ) -> List[DocumentChunk]:
        """
        Divide document into semantic chunks.
        
        Strategy:
        - Respect paragraph and section boundaries
        - Preserve complete code blocks
        - Maintain overlap for context
        - Extract and tag code blocks
        
        Args:
            document: ProcessedDocument to chunk
            chunk_size: Size of chunks in tokens (default from config)
            overlap: Overlap between chunks in tokens (default from config)
            
        Returns:
            List of DocumentChunk objects
        """
        chunk_size = chunk_size or self.chunking_config.chunk_size
        overlap = overlap or self.chunking_config.overlap
        
        logger.info(f"Chunking document {document.document_id} (size={chunk_size}, overlap={overlap})")
        
        # Extract code blocks first
        code_blocks = self.extract_code_blocks(document.content)
        
        # Split content into paragraphs
        paragraphs = self._split_into_paragraphs(document.content)
        
        chunks = []
        current_chunk = []
        current_size = 0
        chunk_index = 0
        start_char = 0
        
        for para in paragraphs:
            para_size = self._estimate_tokens(para)
            
            # Calculate current position (roughly) to check against code blocks
            # (Assuming you keep updating start_char correctly in the real loop)
            current_line = self._get_line_number(document.content, start_char)
            
            # Check if we are currently INSIDE a code block
            is_inside_code = any(cb.start_line <= current_line <= cb.end_line for cb in code_blocks)
            
            # LOGIC CHANGE: Only split if we exceed chunk size AND we are NOT inside a code block
            if current_size + para_size > chunk_size and current_chunk and not is_inside_code:
                # 1. Create chunk from current content
                chunk_content = "\n\n".join(current_chunk)
                chunk = self._create_chunk(
                    document=document,
                    content=chunk_content,
                    chunk_index=chunk_index,
                    start_char=start_char, # Asegúrate de que esto rastrea el inicio real
                    code_blocks=code_blocks
                )
                chunks.append(chunk)
                
                # 2. Start new chunk with overlap
                chunk_index += 1
                overlap_content = self._get_overlap_content(current_chunk, overlap)
                current_chunk = [overlap_content] if overlap_content else []
                current_size = self._estimate_tokens(overlap_content) if overlap_content else 0
                
                # Update start_char for the next chunk's starting position
                start_char += len(chunk_content) - (len(overlap_content) if overlap_content else 0)
            
            # Add paragraph to current chunk
            current_chunk.append(para)
            current_size += para_size
            
            # Update start_char tracking for the NEXT paragraph
            start_char += len(para) + 2 # +2 assuming "\n\n" split
        
        # Create final chunk if there's remaining content
        if current_chunk:
            chunk_content = "\n\n".join(current_chunk)
            chunk = self._create_chunk(
                document=document,
                content=chunk_content,
                chunk_index=chunk_index,
                start_char=start_char,
                code_blocks=code_blocks
            )
            chunks.append(chunk)
        
        logger.info(f"Created {len(chunks)} chunks from document {document.document_id}")
        return chunks
    
    def extract_code_blocks(self, text: str) -> List[CodeBlock]:
        """
        Extract and preserve code blocks from text.
        
        Supports markdown-style code blocks with language tags:
        ```python
        code here
        ```
        
        Args:
            text: Text content to extract code blocks from
            
        Returns:
            List of CodeBlock objects
        """
        code_blocks = []
        
        for match in self.code_block_pattern.finditer(text):
            language = match.group(1) or "unknown"
            code = match.group(2).strip()
            start_pos = match.start()
            end_pos = match.end()
            
            # Calculate line numbers
            start_line = text[:start_pos].count('\n') + 1
            end_line = text[:end_pos].count('\n') + 1
            
            # Extract context before and after
            context_before = self._extract_context(text, start_pos, before=True)
            context_after = self._extract_context(text, end_pos, before=False)
            
            code_block = CodeBlock(
                language=language,
                code=code,
                start_line=start_line,
                end_line=end_line,
                context_before=context_before,
                context_after=context_after
            )
            code_blocks.append(code_block)
        
        logger.debug(f"Extracted {len(code_blocks)} code blocks")
        return code_blocks
    
    def _split_into_paragraphs(self, text: str) -> List[str]:
        """
        Split text into paragraphs while preserving code blocks.
        
        Args:
            text: Text to split
            
        Returns:
            List of paragraph strings
        """
        # Split on double newlines but preserve code blocks
        paragraphs = []
        current_para = []
        in_code_block = False
        
        for line in text.split('\n'):
            # Check for code block markers
            if line.strip().startswith('```'):
                in_code_block = not in_code_block
                current_para.append(line)
            elif in_code_block:
                # Inside code block, keep all lines together
                current_para.append(line)
            elif line.strip() == '':
                # Empty line - end of paragraph
                if current_para:
                    paragraphs.append('\n'.join(current_para))
                    current_para = []
            else:
                current_para.append(line)
        
        # Add final paragraph
        if current_para:
            paragraphs.append('\n'.join(current_para))
        
        return [p for p in paragraphs if p.strip()]
    
    def _estimate_tokens(self, text: str) -> int:
        """
        Estimate number of tokens in text.
        
        Simple heuristic: ~4 characters per token for English text.
        
        Args:
            text: Text to estimate
            
        Returns:
            Estimated token count
        """
        return len(text) // 4
    
    def _get_overlap_content(self, chunks: List[str], overlap_tokens: int) -> str:
        """
        Get overlap content from the end of current chunks.
        
        Args:
            chunks: List of paragraph strings
            overlap_tokens: Number of tokens to overlap
            
        Returns:
            Overlap content string
        """
        if not chunks:
            return ""
        
        # Take content from the end
        overlap_chars = overlap_tokens * 4  # Approximate
        combined = "\n\n".join(chunks)
        
        if len(combined) <= overlap_chars:
            return combined
        
        return combined[-overlap_chars:]
    
    def _create_chunk(
        self,
        document: ProcessedDocument,
        content: str,
        chunk_index: int,
        start_char: int,
        code_blocks: List[CodeBlock]
    ) -> DocumentChunk:
        """
        Create a DocumentChunk from content.
        
        Args:
            document: Source document
            content: Chunk content
            chunk_index: Index of this chunk
            start_char: Starting character position
            code_blocks: All code blocks in document
            
        Returns:
            DocumentChunk object
        """
        end_char = start_char + len(content)
        
        # Find code blocks in this chunk
        chunk_code_blocks = []
        for cb in code_blocks:
            # Check if code block overlaps with this chunk
            cb_start = document.content.find(cb.code, start_char)
            if start_char <= cb_start < end_char:
                chunk_code_blocks.append(cb)
        
        chunk_id = f"{document.document_id}_chunk_{chunk_index}"
        
        return DocumentChunk(
            chunk_id=chunk_id,
            document_id=document.document_id,
            content=content,
            chunk_index=chunk_index,
            start_char=start_char,
            end_char=end_char,
            has_code=len(chunk_code_blocks) > 0,
            code_blocks=chunk_code_blocks,
            metadata={
                "domain": document.domain,
                "source_type": document.document_type,
                "title": document.title
            }
        )
    
    def _extract_context(self, text: str, position: int, before: bool = True, context_size: int = 100) -> str:
        """
        Extract context around a position in text.
        
        Args:
            text: Full text
            position: Position to extract context around
            before: If True, extract before position; else after
            context_size: Number of characters to extract
            
        Returns:
            Context string
        """
        if before:
            start = max(0, position - context_size)
            return text[start:position].strip()
        else:
            end = min(len(text), position + context_size)
            return text[position:end].strip()
    
    def _get_line_number(self, text: str, char_position: int) -> int:
        """
        Get line number for a character position.
        
        Args:
            text: Full text
            char_position: Character position
            
        Returns:
            Line number (1-indexed)
        """
        return text[:char_position].count('\n') + 1
    
    def _generate_document_id(self, file_path: Path) -> str:
        """
        Generate a unique document ID from file path.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Unique document ID
        """
        # Use hash of file path for uniqueness
        path_str = str(file_path.absolute())
        hash_obj = hashlib.md5(path_str.encode())
        return f"doc_{hash_obj.hexdigest()[:12]}"


class DatasetProcessor:
    """
    Processes HuggingFace datasets for RAG ingestion.
    
    Handles:
    - Dataset loading from HuggingFace Hub
    - Format conversion (conversational, Q&A, code, instruction-following)
    - Sampling strategies (random, sequential, stratified)
    - Filtering and cleaning
    - Domain inference
    """
    
    def __init__(self, config: Optional[DatasetConfig] = None):
        """
        Initialize the dataset processor.
        
        Args:
            config: Configuration for dataset processing
        """
        self.config = config or DatasetConfig()
        logger.info(f"DatasetProcessor initialized with cache_dir={self.config.cache_dir}")
    
    def process_huggingface_dataset(
        self,
        dataset_name: str,
        split: str = "train",
        max_samples: Optional[int] = None,
        language_filter: Optional[str] = None,
        sampling_strategy: Optional[str] = None,
        use_streaming: bool = True
    ) -> List[ProcessedDocument]:
        """
        Download and process a dataset from HuggingFace safely.
        
        CRITICAL ARCHITECTURAL CONSTRAINTS:
        1. RAM Limit (28GB supervised by ResourceMonitor):
           - Uses streaming=True by default to prevent OOM errors
           - For random sampling: uses .shuffle(buffer_size=10000) instead of loading full dataset
           - max_samples applied via iteration break (NOT .select() which fails in streaming)
        
        2. Domain Inference:
           - Returns ONLY domains supported by DomainAwareModelRouter
           - Optimized to prioritize 'python' even in 'python-security' datasets
        
        3. Integration with existing components:
           - Uses DocumentProcessor for semantic chunking
           - Respects data formats defined in src/document/models.py
        
        Args:
            dataset_name: Name of the dataset on HuggingFace (e.g., "smcleod/golang-coder")
            split: Dataset split to use (train, test, validation)
            max_samples: Maximum number of samples to process (applied via iteration break)
            language_filter: Filter by programming language (optional)
            sampling_strategy: Sampling strategy ('random', 'sequential', 'stratified')
            use_streaming: Whether to use streaming mode (default=True, HIGHLY RECOMMENDED)
            
        Returns:
            List of ProcessedDocument objects ready for RAG ingestion
            
        Raises:
            ValueError: If dataset loading or processing fails
            
        Example:
            >>> # Process 20K samples from golang dataset with random sampling
            >>> processor.process_huggingface_dataset(
            ...     "smcleod/golang-coder",
            ...     split="train",
            ...     max_samples=20000,
            ...     sampling_strategy="random"
            ... )
            
            >>> # Process cybersecurity dataset with sequential sampling
            >>> processor.process_huggingface_dataset(
            ...     "jason-oneal/mitre-stix-cve-exploitdb",
            ...     split="train",
            ...     max_samples=15000,
            ...     sampling_strategy="sequential"
            ... )
        """
        sampling_strategy = sampling_strategy or self.config.sampling_strategy
        max_samples = max_samples or self.config.max_samples_per_dataset
        
        logger.info(f"Processing HuggingFace dataset: {dataset_name} (Streaming: {use_streaming})")
        
        try:
            # 1. Load dataset with streaming to protect RAM
            dataset = load_dataset(
                dataset_name,
                split=split,
                cache_dir=str(self.config.cache_dir),
                streaming=use_streaming,
                trust_remote_code=True # Recomendado para algunos datasets modernos
            )
            
            # Nota: En modo streaming, len(dataset) puede no estar disponible.
            if not use_streaming:
                logger.info(f"Loaded dataset {dataset_name} with {len(dataset)} examples")
            
            # 2. Si usamos streaming, shuffle funciona distinto (usa un buffer).
            # Aplicamos el shuffle ANTES de filtrar para evitar sesgos si cortamos temprano.
            if sampling_strategy == "random" and use_streaming:
                 # Buffer size 10000 es razonable para mezclar sin ahogar la memoria
                 dataset = dataset.shuffle(seed=self.config.seed, buffer_size=10000)
            elif sampling_strategy == "random" and not use_streaming:
                 dataset = dataset.shuffle(seed=self.config.seed)

            # 3. Apply language filter if specified
            if language_filter:
                dataset = dataset.filter(
                    lambda x: x.get('language', '').lower() == language_filter.lower()
                )
                logger.info(f"Applied language filter: {language_filter}")

            # 4. Convert to documents safely
            documents = []
            
            # En lugar de .select() (que falla en streaming), iteramos y cortamos
            for idx, example in enumerate(dataset):
                if max_samples and len(documents) >= max_samples:
                    logger.info(f"Reached max_samples limit ({max_samples}). Stopping extraction.")
                    break
                    
                try:
                    doc = self._convert_example_to_document(example, dataset_name, idx)
                    documents.append(doc)
                except Exception as e:
                    logger.warning(f"Failed to convert example {idx} from {dataset_name}: {e}")
                    continue
            
            logger.info(f"Converted {len(documents)} examples to documents")
            
            # 5. Filter and clean
            documents = self.filter_and_clean(documents)
            
            logger.info(f"Successfully processed {len(documents)} documents from {dataset_name}")
            return documents
            
        except Exception as e:
            logger.error(f"Error processing dataset {dataset_name}: {e}")
            raise ValueError(f"Failed to process dataset: {e}")
    
    def _convert_example_to_document(
        self,
        example: Dict[str, Any],
        dataset_name: str,
        idx: int
    ) -> ProcessedDocument:
        """
        Convert a dataset example to ProcessedDocument.
        
        Handles different formats intelligently:
        - Conversational: messages, instruction/response
        - Code: code, text, language
        - Q&A: question, answer
        - Generic: concatenate text fields
        
        Args:
            example: Dataset example dictionary
            dataset_name: Name of the dataset
            idx: Example index
            
        Returns:
            ProcessedDocument ready for chunking and RAG ingestion
            
        Raises:
            ValueError: If example format is unrecognizable or empty
        """
        content = ""
        
        # Format 1: Conversational (messages array)
        if 'messages' in example:
            content = self._format_messages(example['messages'])
        
        # Format 2: Instruction-following
        elif 'instruction' in example and 'response' in example:
            instruction = example['instruction']
            response = example['response']
            content = f"Instruction: {instruction}\n\nResponse: {response}"
        
        # Format 3: Q&A
        elif 'question' in example and 'answer' in example:
            question = example['question']
            answer = example['answer']
            content = f"Question: {question}\n\nAnswer: {answer}"
        
        # Format 4: Code with description
        elif 'code' in example:
            text = example.get('text', example.get('description', ''))
            code = example['code']
            language = example.get('language', 'unknown')
            
            if text:
                content = f"{text}\n\n```{language}\n{code}\n```"
            else:
                content = f"```{language}\n{code}\n```"
        
        # Format 5: Generic - concatenate all text fields
        else:
            text_fields = []
            for key, value in example.items():
                if isinstance(value, str) and len(str(value).strip()) > 10:
                    text_fields.append(f"{key.capitalize()}: {value}")
            
            if text_fields:
                content = '\n\n'.join(text_fields)
            else:
                # No valid text fields found - insufficient content
                content = ""
        
        # Validate content is not empty
        if not content or len(content.strip()) < 10:
            raise ValueError(f"Example {idx} from {dataset_name} has insufficient content")
        
        # Generate document ID
        doc_id = f"{dataset_name.replace('/', '_')}_{idx}"
        
        # Infer domain using optimized logic
        domain = self._infer_domain(dataset_name)
        
        # Extract metadata
        metadata = {
            'dataset_name': dataset_name,
            'example_idx': idx,
            'original_fields': list(example.keys()),
            'inferred_domain': domain
        }
        
        # Add language if available
        if 'language' in example:
            metadata['language'] = example['language']
        
        return ProcessedDocument(
            document_id=doc_id,
            source_path=Path(dataset_name),
            document_type="dataset",
            title=f"{dataset_name} - Example {idx}",
            domain=domain,
            content=content,
            metadata=metadata,
            processed_at=datetime.now()
        )
    
    def _format_messages(self, messages: List[Dict[str, str]]) -> str:
        """
        Format conversational messages into text.
        
        Handles different message formats:
        - Standard: {'role': 'user', 'content': '...'}
        - Alternative: {'from': 'human', 'value': '...'}
        
        Args:
            messages: List of message dictionaries
            
        Returns:
            Formatted conversation string
            
        Raises:
            ValueError: If messages format is invalid
        """
        if not messages or not isinstance(messages, list):
            raise ValueError("Messages must be a non-empty list")
        
        formatted = []
        
        for i, msg in enumerate(messages):
            if not isinstance(msg, dict):
                logger.warning(f"Message {i} is not a dictionary, skipping")
                continue
            
            # Extract role (try different field names)
            role = msg.get('role') or msg.get('from') or msg.get('sender') or 'unknown'
            
            # Extract content (try different field names)
            content = msg.get('content') or msg.get('value') or msg.get('text') or ''
            
            if not content.strip():
                logger.warning(f"Message {i} has empty content, skipping")
                continue
            
            # Normalize role names
            role_normalized = role.lower()
            if role_normalized in ['user', 'human', 'person']:
                role_display = 'User'
            elif role_normalized in ['assistant', 'bot', 'ai', 'system']:
                role_display = 'Assistant'
            else:
                role_display = role.capitalize()
            
            formatted.append(f"{role_display}: {content}")
        
        if not formatted:
            raise ValueError("No valid messages found in conversation")
        
        return '\n\n'.join(formatted)
    
    def _infer_domain(self, source_name: str) -> str:
        """
        Infers technical domain from a dataset name or filename.
        
        CRITICAL: Must return ONLY domains supported by DomainAwareModelRouter:
        ['cybersecurity', 'golang', 'networking', 'bash', 'python', 'general']
        
        Priority order optimized to prevent misclassification:
        1. Python (highest priority - even if combined with other keywords)
        2. Cybersecurity
        3. Golang
        4. Networking
        5. Bash
        6. General (fallback)
        
        Args:
            source_name: Dataset name or filename
            
        Returns:
            Domain string from supported list
        """
        name_lower = source_name.lower()
        
        # Priority 1: Python (even if combined with security keywords)
        # Example: "python-security" -> "python", not "cybersecurity"
        if 'python' in name_lower:
            return 'python'
        
        # Priority 2: Cybersecurity keywords
        if any(kw in name_lower for kw in ['cyber', 'exploit', 'vuln', 'cve', 'pentest', 'kali', 'security', 'malware', 'threat']):
            return 'cybersecurity'
        
        # Priority 3: Golang (check for golang or go with word boundaries)
        if 'golang' in name_lower or 'go-' in name_lower or '-go' in name_lower or name_lower.startswith('go_'):
            return 'golang'
        
        # Priority 4: Networking keywords
        if any(kw in name_lower for kw in ['network', 'packet', 'tcp', 'ip', 'routing', 'ospf', 'bgp']):
            return 'networking'
        
        # Priority 5: Bash/Shell keywords
        if 'bash' in name_lower or 'shell' in name_lower or 'sh-' in name_lower or '-sh' in name_lower:
            return 'bash'
        
        # Fallback: general domain
        return 'general'
    
    def filter_and_clean(
        self,
        documents: List[ProcessedDocument],
        min_length: Optional[int] = None,
        max_length: Optional[int] = None,
        remove_duplicates: Optional[bool] = None
    ) -> List[ProcessedDocument]:
        """
        Filter and clean processed documents.
        
        Applies multiple filters:
        1. Length filtering (min/max content length)
        2. Empty content removal
        3. Duplicate detection (content-based hashing)
        4. Invalid character removal
        
        Args:
            documents: List of documents to filter
            min_length: Minimum content length in characters (default from config)
            max_length: Maximum content length in characters (default from config)
            remove_duplicates: Whether to remove duplicates (default from config)
            
        Returns:
            Filtered list of documents
            
        Example:
            >>> # Filter documents with custom length constraints
            >>> filtered = processor.filter_and_clean(
            ...     documents,
            ...     min_length=100,
            ...     max_length=10000,
            ...     remove_duplicates=True
            ... )
        """
        min_length = min_length or self.config.min_length
        max_length = max_length or self.config.max_length
        remove_duplicates = remove_duplicates if remove_duplicates is not None else self.config.remove_duplicates
        
        filtered = []
        seen_content = set()
        
        initial_count = len(documents)
        length_filtered = 0
        empty_filtered = 0
        duplicate_filtered = 0
        
        for doc in documents:
            # Filter by length
            content_length = len(doc.content)
            if content_length < min_length:
                length_filtered += 1
                continue
            if content_length > max_length:
                length_filtered += 1
                continue
            
            # Filter empty content
            if not doc.content.strip():
                empty_filtered += 1
                continue
            
            # Filter duplicates
            if remove_duplicates:
                content_hash = hashlib.md5(doc.content.encode()).hexdigest()
                if content_hash in seen_content:
                    duplicate_filtered += 1
                    continue
                seen_content.add(content_hash)
            
            filtered.append(doc)
        
        # Log filtering statistics
        logger.info(
            f"Filtering results: {initial_count} -> {len(filtered)} documents "
            f"(length_filtered={length_filtered}, empty_filtered={empty_filtered}, "
            f"duplicate_filtered={duplicate_filtered})"
        )
        
        return filtered
    
    def get_dataset_statistics(
        self,
        documents: List[ProcessedDocument]
    ) -> Dict[str, Any]:
        """
        Calculate statistics for processed documents.
        
        Args:
            documents: List of processed documents
            
        Returns:
            Dictionary with statistics:
            - total_documents: Total number of documents
            - total_characters: Total character count
            - avg_length: Average document length
            - domains: Count by domain
            - languages: Count by language (if available)
        """
        if not documents:
            return {
                'total_documents': 0,
                'total_characters': 0,
                'avg_length': 0,
                'domains': {},
                'languages': {}
            }
        
        total_chars = sum(len(doc.content) for doc in documents)
        avg_length = total_chars / len(documents)
        
        # Count by domain
        domains = {}
        for doc in documents:
            domain = doc.domain
            domains[domain] = domains.get(domain, 0) + 1
        
        # Count by language (if available in metadata)
        languages = {}
        for doc in documents:
            lang = doc.metadata.get('language')
            if lang:
                languages[lang] = languages.get(lang, 0) + 1
        
        return {
            'total_documents': len(documents),
            'total_characters': total_chars,
            'avg_length': avg_length,
            'min_length': min(len(doc.content) for doc in documents),
            'max_length': max(len(doc.content) for doc in documents),
            'domains': domains,
            'languages': languages
        }
    
    def batch_process_datasets(
        self,
        dataset_configs: List[Dict[str, Any]]
    ) -> Dict[str, List[ProcessedDocument]]:
        """
        Process multiple datasets in batch.
        
        Useful for ingesting all datasets for a specific domain at once.
        
        Args:
            dataset_configs: List of dataset configuration dictionaries
                Each dict should contain:
                - dataset_name: str (required)
                - split: str (optional, default='train')
                - max_samples: int (optional)
                - language_filter: str (optional)
                - sampling_strategy: str (optional)
            
        Returns:
            Dictionary mapping dataset names to lists of ProcessedDocuments
            
        Example:
            >>> configs = [
            ...     {'dataset_name': 'smcleod/golang-coder', 'max_samples': 20000},
            ...     {'dataset_name': 'ExAi/Code-Golang-QA-2k', 'max_samples': 2000}
            ... ]
            >>> results = processor.batch_process_datasets(configs)
        """
        results = {}
        
        for i, config in enumerate(dataset_configs):
            dataset_name = config.get('dataset_name')
            if not dataset_name:
                logger.error(f"Dataset config {i} missing 'dataset_name', skipping")
                continue
            
            logger.info(f"Processing dataset {i+1}/{len(dataset_configs)}: {dataset_name}")
            
            try:
                documents = self.process_huggingface_dataset(
                    dataset_name=dataset_name,
                    split=config.get('split', 'train'),
                    max_samples=config.get('max_samples'),
                    language_filter=config.get('language_filter'),
                    sampling_strategy=config.get('sampling_strategy')
                )
                
                results[dataset_name] = documents
                logger.info(f"Successfully processed {len(documents)} documents from {dataset_name}")
                
            except Exception as e:
                logger.error(f"Failed to process dataset {dataset_name}: {e}")
                results[dataset_name] = []
        
        return results
