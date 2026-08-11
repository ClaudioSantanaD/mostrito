"""
Example script demonstrating dataset ingestion pipeline usage.

This script shows how to use the DatasetIngestor to process HuggingFace
datasets and prepare them for ChromaDB insertion.
"""

import logging
from pathlib import Path

from src.document.ingestion_pipeline import DatasetIngestor, DATASETS_CONFIG
from src.document.models import DatasetConfig, ChunkingConfig


def setup_logging():
    """Configure logging for the ingestion process."""
    # Create logs directory if it doesn't exist
    Path("logs").mkdir(exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/ingestion_example.log'),
            logging.StreamHandler()
        ]
    )


def example_ingest_single_domain():
    """Example: Ingest a single domain (cybersecurity)."""
    print("\n" + "=" * 80)
    print("EXAMPLE 1: Ingest Single Domain (Cybersecurity)")
    print("=" * 80 + "\n")
    
    # Create ingestor
    ingestor = DatasetIngestor(
        dataset_config=DatasetConfig(
            cache_dir=Path("./data/datasets_cache"),
            max_samples_per_dataset=1000,  # Limit for testing
            sampling_strategy="random"
        ),
        use_streaming=True
    )
    
    # Ingest cybersecurity domain
    result = ingestor.ingest_domain('cybersecurity')
    
    print(f"\nResults:")
    print(f"  - Domain: {result.domain}")
    print(f"  - Total chunks: {len(result.chunks)}")
    print(f"  - Datasets processed: {result.metadata['num_datasets']}")
    print(f"  - Documents: {result.metadata['num_documents']}")
    print(f"  - Processing time: {result.metadata['processing_time']:.2f}s")
    
    # Show sample chunk
    if result.chunks:
        sample_chunk = result.chunks[0]
        print(f"\nSample chunk:")
        print(f"  - ID: {sample_chunk.chunk_id}")
        print(f"  - Length: {len(sample_chunk.content)} chars")
        print(f"  - Has code: {sample_chunk.has_code}")
        print(f"  - Content preview: {sample_chunk.content[:200]}...")
    
    return result


def example_ingest_all_domains():
    """Example: Ingest all domains."""
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Ingest All Domains")
    print("=" * 80 + "\n")
    
    # Create ingestor with limited samples for testing
    ingestor = DatasetIngestor(
        dataset_config=DatasetConfig(
            cache_dir=Path("./data/datasets_cache"),
            max_samples_per_dataset=500,  # Limit for testing
            sampling_strategy="random"
        ),
        chunking_config=ChunkingConfig(
            chunk_size=512,
            overlap=50
        ),
        use_streaming=True
    )
    
    # Ingest all domains
    results = ingestor.ingest_all_domains()
    
    # Generate summary
    summary = ingestor.get_ingestion_summary(results)
    
    print("\n" + "=" * 80)
    print("INGESTION SUMMARY")
    print("=" * 80)
    print(f"Total domains: {summary['total_domains']}")
    print(f"Successful domains: {summary['successful_domains']}")
    print(f"Total datasets: {summary['total_datasets']}")
    print(f"Total documents: {summary['total_documents']}")
    print(f"Total chunks: {summary['total_chunks']}")
    print(f"Total time: {summary['total_processing_time']:.2f}s")
    print(f"\nChunks by domain:")
    for domain, count in summary['chunks_by_domain'].items():
        print(f"  - {domain}: {count}")
    print("=" * 80)
    
    return results


def example_view_dataset_config():
    """Example: View configured datasets."""
    print("\n" + "=" * 80)
    print("EXAMPLE 3: View Dataset Configuration")
    print("=" * 80 + "\n")
    
    total_datasets = 0
    
    for domain, datasets in DATASETS_CONFIG.items():
        print(f"\n{domain.upper()}:")
        print(f"  Datasets: {len(datasets)}")
        total_datasets += len(datasets)
        
        for dataset_entry in datasets:
            if isinstance(dataset_entry, tuple):
                dataset_name, config = dataset_entry
                print(f"    - {dataset_name}")
                print(f"      Config: {config}")
            else:
                print(f"    - {dataset_entry}")
    
    print(f"\nTotal datasets across all domains: {total_datasets}")


def example_prepare_for_chromadb():
    """Example: Prepare chunks for ChromaDB insertion."""
    print("\n" + "=" * 80)
    print("EXAMPLE 4: Prepare Chunks for ChromaDB")
    print("=" * 80 + "\n")
    
    # Ingest a small sample
    ingestor = DatasetIngestor(
        dataset_config=DatasetConfig(
            max_samples_per_dataset=100,
            sampling_strategy="sequential"
        ),
        use_streaming=True
    )
    
    result = ingestor.ingest_domain('python')
    
    print(f"Prepared {len(result.chunks)} chunks for ChromaDB insertion")
    print("\nChunk structure (ready for ChromaDB):")
    
    if result.chunks:
        chunk = result.chunks[0]
        print(f"  - chunk_id: {chunk.chunk_id}")
        print(f"  - document_id: {chunk.document_id}")
        print(f"  - content: {chunk.content[:100]}...")
        print(f"  - metadata: {chunk.metadata}")
        print(f"  - has_code: {chunk.has_code}")
        print(f"  - code_blocks: {len(chunk.code_blocks)}")
    
    print("\n✓ These chunks can be directly inserted into ChromaDB (task 8.x)")
    
    return result


def main():
    """Run all examples."""
    setup_logging()
    
    print("\n" + "=" * 80)
    print("DATASET INGESTION PIPELINE EXAMPLES")
    print("=" * 80)
    
    # Example 1: View configuration
    example_view_dataset_config()
    
    # Example 2: Ingest single domain (uncomment to run)
    # example_ingest_single_domain()
    
    # Example 3: Ingest all domains (uncomment to run)
    # example_ingest_all_domains()
    
    # Example 4: Prepare for ChromaDB (uncomment to run)
    # example_prepare_for_chromadb()
    
    print("\n" + "=" * 80)
    print("Examples complete!")
    print("Uncomment the example functions you want to run.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
