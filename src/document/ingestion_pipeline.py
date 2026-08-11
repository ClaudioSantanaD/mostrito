"""
Dataset ingestion pipeline for multi-domain RAG system.

This module orchestrates the ingestion of ~107K examples from HuggingFace
across all technical domains (cybersecurity, golang, python, bash, networking).

Key features:
- Sequential dataset processing to manage 28GB RAM limit
- Fault tolerance with per-dataset error handling
- Detailed logging and statistics tracking
- Memory cleanup after each dataset
- Preparation of data structures for ChromaDB insertion
"""

import gc
import logging
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass

from src.document.processor import DatasetProcessor, DocumentProcessor
from src.document.models import (
    ProcessedDocument,
    DocumentChunk,
    DatasetConfig,
    ChunkingConfig
)

logger = logging.getLogger(__name__)


# Dataset configuration by domain
DATASETS_CONFIG = {
    'cybersecurity': [
        'jason-oneal/mitre-stix-cve-exploitdb',
        'AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.0',
        'Waiper/ExploitDB_DataSet',
        'suryanshp1/kali-linux-pentesting-data',
        'CIRCL/vulnerability-cwe-patch'
    ],
    'golang': [
        ('smcleod/golang-coder', {'max_samples': 20000}),  # CRITICAL: limit to 20K
        'ExAi/Code-Golang-QA-2k'
    ],
    'python': [
        'ammarnasr/Python-Security-Code-Dataset'
    ],
    'bash': [
        'jragsdale1/ShIO-bash-26.1',
        'aelhalili/bash-commands-dataset',
        'Mitchins/NL-SHELL-MULTI'
    ],
    'networking': [
        'darkknight25/Networking_Commands_Dataset',
        'RazinAleks/SO-Python_QA-Networking_and_APIs_class',
        'Devilishcode/Debian_Hacking_Networking'
    ]
}


@dataclass
class DomainIngestResult:
    """Result of ingesting a single domain."""
    domain: str
    chunks: List[DocumentChunk]
    metadata: Dict[str, Any]
    
    def __repr__(self) -> str:
        return (
            f"DomainIngestResult(domain='{self.domain}', "
            f"num_chunks={len(self.chunks)}, "
            f"datasets={self.metadata.get('num_datasets', 0)})"
        )


@dataclass
class DatasetIngestResult:
    """Result of ingesting a single dataset."""
    dataset_name: str
    domain: str
    num_documents: int
    num_chunks: int
    processing_time: float
    success: bool
    error: Optional[str] = None
    
    def __repr__(self) -> str:
        status = "SUCCESS" if self.success else f"FAILED: {self.error}"
        return (
            f"DatasetIngestResult(dataset='{self.dataset_name}', "
            f"domain='{self.domain}', docs={self.num_documents}, "
            f"chunks={self.num_chunks}, time={self.processing_time:.2f}s, "
            f"status={status})"
        )


class DatasetIngestor:
    """
    Orchestrates ingestion of HuggingFace datasets for RAG system.
    
    This class manages the complete pipeline:
    1. Download datasets from HuggingFace (streaming mode)
    2. Convert to ProcessedDocument format
    3. Chunk documents semantically
    4. Prepare data structures for ChromaDB insertion
    5. Memory management and cleanup
    
    Memory Management Strategy:
    - Process datasets sequentially (one at a time)
    - Use streaming mode for large datasets
    - Clear intermediate data structures after each dataset
    - Force garbage collection between datasets
    - Monitor memory usage throughout
    
    Example:
        >>> ingestor = DatasetIngestor()
        >>> # Ingest all domains
        >>> results = ingestor.ingest_all_domains()
        >>> # Or ingest specific domain
        >>> result = ingestor.ingest_domain('cybersecurity')
    """
    
    def __init__(
        self,
        dataset_config: Optional[DatasetConfig] = None,
        chunking_config: Optional[ChunkingConfig] = None,
        use_streaming: bool = True
    ):
        """
        Initialize the dataset ingestor.
        
        Args:
            dataset_config: Configuration for dataset processing
            chunking_config: Configuration for document chunking
            use_streaming: Whether to use streaming mode (HIGHLY RECOMMENDED)
        """
        self.dataset_processor = DatasetProcessor(config=dataset_config)
        self.document_processor = DocumentProcessor(chunking_config=chunking_config)
        self.use_streaming = use_streaming
        
        logger.info(
            f"DatasetIngestor initialized (streaming={use_streaming}, "
            f"cache_dir={self.dataset_processor.config.cache_dir})"
        )
    
    def ingest_all_domains(self) -> Dict[str, DomainIngestResult]:
        """
        Ingest datasets for all domains.
        
        Processes all domains sequentially to manage memory constraints.
        Each domain is processed completely before moving to the next.
        
        Returns:
            Dictionary mapping domain names to DomainIngestResult objects
            
        Example:
            >>> ingestor = DatasetIngestor()
            >>> results = ingestor.ingest_all_domains()
            >>> for domain, result in results.items():
            ...     print(f"{domain}: {len(result.chunks)} chunks")
        """
        logger.info("=" * 80)
        logger.info("Starting ingestion of ALL domains")
        logger.info(f"Total domains: {len(DATASETS_CONFIG)}")
        logger.info(f"Total datasets: {sum(len(datasets) for datasets in DATASETS_CONFIG.values())}")
        logger.info("=" * 80)
        
        overall_start = time.time()
        results = {}
        
        for domain in DATASETS_CONFIG.keys():
            logger.info(f"\n{'=' * 80}")
            logger.info(f"Processing domain: {domain.upper()}")
            logger.info(f"{'=' * 80}")
            
            try:
                result = self.ingest_domain(domain)
                results[domain] = result
                
                logger.info(f"✓ Domain '{domain}' completed successfully")
                logger.info(f"  - Chunks: {len(result.chunks)}")
                logger.info(f"  - Datasets: {result.metadata.get('num_datasets', 0)}")
                
            except Exception as e:
                logger.error(f"✗ Failed to process domain '{domain}': {e}", exc_info=True)
                # Create empty result for failed domain
                results[domain] = DomainIngestResult(
                    domain=domain,
                    chunks=[],
                    metadata={
                        'error': str(e),
                        'num_datasets': 0,
                        'num_documents': 0,
                        'processing_time': 0.0
                    }
                )
            
            # Force garbage collection between domains
            gc.collect()
        
        overall_time = time.time() - overall_start
        
        # Log final statistics
        logger.info("\n" + "=" * 80)
        logger.info("INGESTION COMPLETE - FINAL STATISTICS")
        logger.info("=" * 80)
        
        total_chunks = sum(len(result.chunks) for result in results.values())
        successful_domains = sum(1 for r in results.values() if len(r.chunks) > 0)
        
        logger.info(f"Total domains processed: {len(results)}")
        logger.info(f"Successful domains: {successful_domains}")
        logger.info(f"Total chunks generated: {total_chunks}")
        logger.info(f"Total processing time: {overall_time:.2f}s")
        logger.info(f"Average time per domain: {overall_time / len(results):.2f}s")
        
        for domain, result in results.items():
            logger.info(
                f"  - {domain}: {len(result.chunks)} chunks, "
                f"{result.metadata.get('num_datasets', 0)} datasets"
            )
        
        logger.info("=" * 80)
        
        return results
    
    def ingest_domain(self, domain: str) -> DomainIngestResult:
        """
        Ingest all datasets for a specific domain.
        
        Processes datasets sequentially with memory management:
        1. Load dataset (streaming mode)
        2. Convert to ProcessedDocument
        3. Chunk documents
        4. Collect chunks
        5. Clear intermediate data
        6. Force garbage collection
        
        Args:
            domain: Domain name ('cybersecurity', 'golang', 'python', 'bash', 'networking')
            
        Returns:
            DomainIngestResult with all chunks and metadata
            
        Raises:
            ValueError: If domain is not recognized
            
        Example:
            >>> ingestor = DatasetIngestor()
            >>> result = ingestor.ingest_domain('cybersecurity')
            >>> print(f"Generated {len(result.chunks)} chunks")
        """
        if domain not in DATASETS_CONFIG:
            raise ValueError(
                f"Unknown domain: {domain}. "
                f"Valid domains: {list(DATASETS_CONFIG.keys())}"
            )
        
        logger.info(f"Starting ingestion for domain: {domain}")
        domain_start = time.time()
        
        datasets = DATASETS_CONFIG[domain]
        all_chunks = []
        dataset_results = []
        
        logger.info(f"Domain '{domain}' has {len(datasets)} datasets to process")
        
        for i, dataset_entry in enumerate(datasets, 1):
            logger.info(f"\n{'-' * 60}")
            logger.info(f"Processing dataset {i}/{len(datasets)} for domain '{domain}'")
            logger.info(f"{'-' * 60}")
            
            # Parse dataset entry (can be string or tuple with config)
            if isinstance(dataset_entry, tuple):
                dataset_name, dataset_config = dataset_entry
            else:
                dataset_name = dataset_entry
                dataset_config = {}
            
            try:
                # Process single dataset
                result = self._ingest_single_dataset(
                    dataset_name=dataset_name,
                    domain=domain,
                    **dataset_config
                )
                
                dataset_results.append(result)
                
                if result.success:
                    # Collect chunks from this dataset
                    # Note: chunks are already in result metadata
                    chunks = result.metadata.get('chunks', [])
                    all_chunks.extend(chunks)
                    
                    logger.info(f"✓ Dataset '{dataset_name}' completed successfully")
                    logger.info(f"  - Documents: {result.num_documents}")
                    logger.info(f"  - Chunks: {result.num_chunks}")
                    logger.info(f"  - Time: {result.processing_time:.2f}s")
                else:
                    logger.error(f"✗ Dataset '{dataset_name}' failed: {result.error}")
                
            except Exception as e:
                logger.error(
                    f"✗ Unexpected error processing dataset '{dataset_name}': {e}",
                    exc_info=True
                )
                # Create failed result
                dataset_results.append(DatasetIngestResult(
                    dataset_name=dataset_name,
                    domain=domain,
                    num_documents=0,
                    num_chunks=0,
                    processing_time=0.0,
                    success=False,
                    error=str(e)
                ))
            
            # CRITICAL: Memory cleanup after each dataset
            gc.collect()
        
        domain_time = time.time() - domain_start
        
        # Calculate domain statistics
        successful_datasets = sum(1 for r in dataset_results if r.success)
        total_documents = sum(r.num_documents for r in dataset_results if r.success)
        total_chunks = len(all_chunks)
        
        metadata = {
            'domain': domain,
            'num_datasets': len(datasets),
            'successful_datasets': successful_datasets,
            'failed_datasets': len(datasets) - successful_datasets,
            'num_documents': total_documents,
            'num_chunks': total_chunks,
            'processing_time': domain_time,
            'dataset_results': dataset_results,
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info(f"\nDomain '{domain}' ingestion complete:")
        logger.info(f"  - Successful datasets: {successful_datasets}/{len(datasets)}")
        logger.info(f"  - Total documents: {total_documents}")
        logger.info(f"  - Total chunks: {total_chunks}")
        logger.info(f"  - Processing time: {domain_time:.2f}s")
        
        return DomainIngestResult(
            domain=domain,
            chunks=all_chunks,
            metadata=metadata
        )
    
    def _ingest_single_dataset(
        self,
        dataset_name: str,
        domain: str,
        max_samples: Optional[int] = None,
        split: str = "train",
        sampling_strategy: Optional[str] = None
    ) -> DatasetIngestResult:
        """
        Ingest a single dataset with full pipeline.
        
        Pipeline steps:
        1. Download/stream dataset from HuggingFace
        2. Convert examples to ProcessedDocument
        3. Chunk documents semantically
        4. Prepare chunks for ChromaDB
        5. Clean up memory
        
        Args:
            dataset_name: HuggingFace dataset name
            domain: Domain for this dataset
            max_samples: Maximum samples to process (None = all)
            split: Dataset split to use
            sampling_strategy: Sampling strategy ('random', 'sequential')
            
        Returns:
            DatasetIngestResult with processing statistics
        """
        logger.info(f"Ingesting dataset: {dataset_name}")
        logger.info(f"  - Domain: {domain}")
        logger.info(f"  - Max samples: {max_samples or 'unlimited'}")
        logger.info(f"  - Split: {split}")
        logger.info(f"  - Streaming: {self.use_streaming}")
        
        start_time = time.time()
        
        try:
            # Step 1: Download and process dataset
            logger.info(f"Step 1/3: Downloading dataset '{dataset_name}'...")
            documents = self.dataset_processor.process_huggingface_dataset(
                dataset_name=dataset_name,
                split=split,
                max_samples=max_samples,
                sampling_strategy=sampling_strategy,
                use_streaming=self.use_streaming
            )
            
            if not documents:
                logger.warning(f"No documents extracted from dataset '{dataset_name}'")
                return DatasetIngestResult(
                    dataset_name=dataset_name,
                    domain=domain,
                    num_documents=0,
                    num_chunks=0,
                    processing_time=time.time() - start_time,
                    success=False,
                    error="No documents extracted"
                )
            
            logger.info(f"  ✓ Extracted {len(documents)} documents")
            
            # Step 2: Chunk documents
            logger.info(f"Step 2/3: Chunking {len(documents)} documents...")
            all_chunks = []
            
            for doc_idx, document in enumerate(documents):
                try:
                    chunks = self.document_processor.chunk_document(document)
                    all_chunks.extend(chunks)
                    
                    if (doc_idx + 1) % 100 == 0:
                        logger.info(f"  - Chunked {doc_idx + 1}/{len(documents)} documents...")
                        
                except Exception as e:
                    logger.warning(
                        f"Failed to chunk document {document.document_id}: {e}"
                    )
                    continue
            
            logger.info(f"  ✓ Generated {len(all_chunks)} chunks")
            
            # Step 3: Prepare for ChromaDB (structure is ready)
            logger.info(f"Step 3/3: Preparing chunks for ChromaDB...")
            # Chunks are already in the correct format (DocumentChunk objects)
            # They can be directly inserted into ChromaDB in task 8.x
            logger.info(f"  ✓ Chunks ready for insertion")
            
            processing_time = time.time() - start_time
            
            # Create result with chunks in metadata
            result = DatasetIngestResult(
                dataset_name=dataset_name,
                domain=domain,
                num_documents=len(documents),
                num_chunks=len(all_chunks),
                processing_time=processing_time,
                success=True
            )
            
            # Store chunks in metadata for collection
            result.metadata = {
                'chunks': all_chunks,
                'dataset_name': dataset_name,
                'domain': domain
            }
            
            # CRITICAL: Clear intermediate data structures
            documents.clear()
            
            return result
            
        except Exception as e:
            logger.error(
                f"Error processing dataset '{dataset_name}': {e}",
                exc_info=True
            )
            
            return DatasetIngestResult(
                dataset_name=dataset_name,
                domain=domain,
                num_documents=0,
                num_chunks=0,
                processing_time=time.time() - start_time,
                success=False,
                error=str(e)
            )
    
    def get_ingestion_summary(
        self,
        results: Dict[str, DomainIngestResult]
    ) -> Dict[str, Any]:
        """
        Generate summary statistics for ingestion results.
        
        Args:
            results: Dictionary of domain results from ingest_all_domains()
            
        Returns:
            Dictionary with summary statistics
        """
        total_chunks = sum(len(result.chunks) for result in results.values())
        total_datasets = sum(
            result.metadata.get('num_datasets', 0)
            for result in results.values()
        )
        total_documents = sum(
            result.metadata.get('num_documents', 0)
            for result in results.values()
        )
        total_time = sum(
            result.metadata.get('processing_time', 0.0)
            for result in results.values()
        )
        
        successful_domains = sum(
            1 for result in results.values()
            if len(result.chunks) > 0
        )
        
        chunks_by_domain = {
            domain: len(result.chunks)
            for domain, result in results.items()
        }
        
        return {
            'total_domains': len(results),
            'successful_domains': successful_domains,
            'total_datasets': total_datasets,
            'total_documents': total_documents,
            'total_chunks': total_chunks,
            'total_processing_time': total_time,
            'chunks_by_domain': chunks_by_domain,
            'avg_chunks_per_domain': total_chunks / len(results) if results else 0,
            'avg_time_per_domain': total_time / len(results) if results else 0
        }


def main():
    """
    Example usage of DatasetIngestor.
    
    This demonstrates how to use the ingestion pipeline to process
    all datasets and prepare them for ChromaDB insertion.
    """
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/ingestion.log'),
            logging.StreamHandler()
        ]
    )
    
    logger.info("Starting dataset ingestion pipeline")
    
    # Create ingestor with default configuration
    ingestor = DatasetIngestor(
        dataset_config=DatasetConfig(
            cache_dir=Path("./data/datasets_cache"),
            processed_dir=Path("./data/datasets_processed"),
            max_samples_per_dataset=None,  # Process all samples
            sampling_strategy="random"
        ),
        chunking_config=ChunkingConfig(
            chunk_size=512,
            overlap=50
        ),
        use_streaming=True  # CRITICAL for memory management
    )
    
    # Option 1: Ingest all domains
    logger.info("Ingesting all domains...")
    results = ingestor.ingest_all_domains()
    
    # Option 2: Ingest specific domain
    # logger.info("Ingesting cybersecurity domain...")
    # result = ingestor.ingest_domain('cybersecurity')
    
    # Generate summary
    summary = ingestor.get_ingestion_summary(results)
    
    logger.info("\n" + "=" * 80)
    logger.info("INGESTION SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Total domains: {summary['total_domains']}")
    logger.info(f"Successful domains: {summary['successful_domains']}")
    logger.info(f"Total datasets: {summary['total_datasets']}")
    logger.info(f"Total documents: {summary['total_documents']}")
    logger.info(f"Total chunks: {summary['total_chunks']}")
    logger.info(f"Total time: {summary['total_processing_time']:.2f}s")
    logger.info(f"\nChunks by domain:")
    for domain, count in summary['chunks_by_domain'].items():
        logger.info(f"  - {domain}: {count}")
    logger.info("=" * 80)
    
    # The results are now ready for ChromaDB insertion (task 8.x)
    logger.info("\n✓ Ingestion pipeline complete!")
    logger.info("Chunks are ready for ChromaDB insertion (task 8.x)")
    
    return results


if __name__ == "__main__":
    main()
