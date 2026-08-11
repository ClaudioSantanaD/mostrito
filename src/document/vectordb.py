"""VectorDB Manager for multi-domain document storage and retrieval.

This module provides the storage layer for the RAG pipeline, managing
ChromaDB collections for each technical domain. It handles batch processing
of document chunks to respect memory constraints and provides filtered
search capabilities.

Collections:
- cybersecurity_docs: Cybersecurity documentation and exploits
- golang_docs: Golang code and documentation
- python_docs: Python security code and documentation
- bash_docs: Bash/Shell scripting and commands
- networking_docs: Networking protocols and configuration
"""

import gc
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import chromadb
from chromadb.config import Settings
from chromadb.api.models.Collection import Collection

from .models import DocumentChunk
from .embeddings import BaseEmbedder, EmbedderFactory

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Result from vector database search."""

    chunk_id: str
    document_id: str
    content: str
    distance: float  # Lower is better (cosine distance)
    metadata: Dict[str, Any]
    score: float  # Similarity score (1 - distance), higher is better


@dataclass
class VectorDBConfig:
    """Configuration for VectorDB Manager."""

    persist_directory: Path = Path("./data/vectordb")
    batch_size: int = 100  # Batch size for ingestion
    max_batch_size: int = 200  # Maximum batch size
    enable_persistence: bool = True
    anonymized_telemetry: bool = False


class VectorDBManager:
    """Manager for ChromaDB vector database with multi-domain support.

    This class provides the storage layer for the RAG pipeline, managing
    separate collections for each technical domain. It handles batch
    processing to avoid memory overflow and provides filtered search.

    Memory Management:
    - Batch processing (100-200 chunks at a time)
    - Explicit garbage collection after large operations
    - Lazy loading of embedders via EmbedderFactory
    """

    # Domain to collection name mapping
    DOMAIN_COLLECTIONS = {
        "cybersecurity": "cybersecurity_docs",
        "golang": "golang_docs",
        "python": "python_docs",
        "bash": "bash_docs",
        "networking": "networking_docs",
    }

    # Domain to embedding model mapping
    DOMAIN_EMBEDDINGS = {
        "cybersecurity": "securebert",
        "golang": "nomic",
        "python": "nomic",
        "bash": "qwen-shell",
        "networking": "nomic",
    }

    def __init__(
        self,
        config: Optional[VectorDBConfig] = None,
        embedder_factory: Optional[EmbedderFactory] = None,
    ):
        """Initialize VectorDB Manager.

        Args:
            config: Configuration for VectorDB
            embedder_factory: Factory for creating embedders (optional)
        """
        self.config = config or VectorDBConfig()
        self.embedder_factory = embedder_factory or EmbedderFactory()

        # Ensure persist directory exists
        self.config.persist_directory.mkdir(parents=True, exist_ok=True)

        # Initialize ChromaDB client
        self._client = self._init_client()

        # Cache for collections
        self._collections: Dict[str, Collection] = {}

        # Initialize collections for all domains
        self._init_collections()

        logger.info(
            f"VectorDBManager initialized with {len(self.DOMAIN_COLLECTIONS)} collections"
        )

    def _init_client(self) -> chromadb.Client:
        """Initialize ChromaDB client with persistence."""
        settings = Settings(
            persist_directory=str(self.config.persist_directory),
            anonymized_telemetry=self.config.anonymized_telemetry,
        )

        if self.config.enable_persistence:
            client = chromadb.PersistentClient(
                path=str(self.config.persist_directory), settings=settings
            )
            logger.info(f"ChromaDB persistent client initialized at {self.config.persist_directory}")
        else:
            client = chromadb.Client(settings=settings)
            logger.info("ChromaDB ephemeral client initialized")

        return client

    def _init_collections(self) -> None:
        """Initialize or get existing collections for all domains."""
        for domain, collection_name in self.DOMAIN_COLLECTIONS.items():
            try:
                # Get or create collection
                collection = self._client.get_or_create_collection(
                    name=collection_name,
                    metadata={
                        "domain": domain,
                        "embedding_model": self.DOMAIN_EMBEDDINGS[domain],
                        "description": f"Collection for {domain} domain documents",
                    },
                )
                self._collections[domain] = collection
                logger.info(
                    f"Collection '{collection_name}' initialized for domain '{domain}' "
                    f"(count: {collection.count()})"
                )
            except Exception as e:
                logger.error(
                    f"Failed to initialize collection for domain '{domain}': {e}",
                    exc_info=True,
                )
                raise

    def get_collection(self, domain: str) -> Collection:
        """Get collection for a specific domain.

        Args:
            domain: Technical domain (cybersecurity, golang, python, bash, networking)

        Returns:
            ChromaDB collection for the domain

        Raises:
            ValueError: If domain is not supported
        """
        if domain not in self.DOMAIN_COLLECTIONS:
            raise ValueError(
                f"Unsupported domain: {domain}. "
                f"Supported domains: {list(self.DOMAIN_COLLECTIONS.keys())}"
            )

        return self._collections[domain]

    def add_chunks(
        self,
        chunks: List[DocumentChunk],
        domain: str,
        embedder: Optional[BaseEmbedder] = None,
        batch_size: Optional[int] = None,
    ) -> int:
        """Add document chunks to the vector database with batch processing.

        This method processes chunks in batches to avoid memory overflow.
        It generates embeddings for each chunk and stores them with metadata.

        Args:
            chunks: List of DocumentChunk objects to add
            domain: Technical domain for the chunks
            embedder: Embedder to use (if None, creates one for the domain)
            batch_size: Batch size for processing (default: config.batch_size)

        Returns:
            Number of chunks successfully added

        Raises:
            ValueError: If domain is not supported
        """
        if not chunks:
            logger.warning("No chunks provided to add_chunks")
            return 0

        # Get collection for domain
        collection = self.get_collection(domain)

        # Get or create embedder
        if embedder is None:
            embedder_type = self.DOMAIN_EMBEDDINGS[domain]
            embedder = self.embedder_factory.create_embedder_by_type(embedder_type)
            embedder.load()
            should_unload = True
        else:
            should_unload = False

        # Use configured batch size if not specified
        batch_size = batch_size or self.config.batch_size

        total_added = 0
        num_batches = (len(chunks) + batch_size - 1) // batch_size

        logger.info(
            f"Adding {len(chunks)} chunks to '{domain}' collection in {num_batches} batches"
        )

        try:
            for batch_idx in range(num_batches):
                start_idx = batch_idx * batch_size
                end_idx = min(start_idx + batch_size, len(chunks))
                batch_chunks = chunks[start_idx:end_idx]

                # Extract texts for embedding
                texts = [chunk.content for chunk in batch_chunks]

                # Generate embeddings
                logger.debug(
                    f"Generating embeddings for batch {batch_idx + 1}/{num_batches} "
                    f"({len(batch_chunks)} chunks)"
                )
                embeddings = embedder.encode(texts, normalize=True)

                # Prepare data for ChromaDB
                ids = [chunk.chunk_id for chunk in batch_chunks]
                metadatas = [
                    {
                        "document_id": chunk.document_id,
                        "domain": domain,
                        "has_code": chunk.has_code,
                        "chunk_index": chunk.chunk_index,
                        "start_char": chunk.start_char,
                        "end_char": chunk.end_char,
                        # Add custom metadata from chunk
                        **{
                            k: v
                            for k, v in chunk.metadata.items()
                            if isinstance(v, (str, int, float, bool))
                        },
                    }
                    for chunk in batch_chunks
                ]

                # Add to collection
                collection.add(
                    ids=ids,
                    embeddings=embeddings.tolist(),
                    documents=texts,
                    metadatas=metadatas,
                )

                total_added += len(batch_chunks)
                logger.info(
                    f"Batch {batch_idx + 1}/{num_batches} added "
                    f"({total_added}/{len(chunks)} total)"
                )

                # Force garbage collection after each batch
                gc.collect()

        except Exception as e:
            logger.error(
                f"Error adding chunks to collection '{domain}': {e}", exc_info=True
            )
            raise
        finally:
            # Unload embedder if we created it
            if should_unload and embedder.is_loaded:
                embedder.unload()

        logger.info(
            f"Successfully added {total_added} chunks to '{domain}' collection"
        )
        return total_added

    def search(
        self,
        query: str,
        domain: str,
        top_k: int = 5,
        embedder: Optional[BaseEmbedder] = None,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Search for relevant chunks in a specific domain collection.

        Args:
            query: Search query text
            domain: Technical domain to search in
            top_k: Number of results to return
            embedder: Embedder to use (if None, creates one for the domain)
            filter_metadata: Optional metadata filters (e.g., {"has_code": True})

        Returns:
            List of SearchResult objects sorted by relevance

        Raises:
            ValueError: If domain is not supported
        """
        # Get collection for domain
        collection = self.get_collection(domain)

        # Get or create embedder
        if embedder is None:
            embedder_type = self.DOMAIN_EMBEDDINGS[domain]
            embedder = self.embedder_factory.create_embedder_by_type(embedder_type)
            embedder.load()
            should_unload = True
        else:
            should_unload = False

        try:
            # Generate query embedding
            query_embedding = embedder.encode(query, normalize=True)

            # Perform search
            results = collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=top_k,
                where=filter_metadata,
                include=["documents", "metadatas", "distances"],
            )

            # Convert to SearchResult objects
            search_results = []
            if results["ids"] and len(results["ids"]) > 0:
                for i in range(len(results["ids"][0])):
                    chunk_id = results["ids"][0][i]
                    document = results["documents"][0][i]
                    metadata = results["metadatas"][0][i]
                    distance = results["distances"][0][i]

                    # Convert distance to similarity score (1 - distance)
                    score = 1.0 - distance

                    search_results.append(
                        SearchResult(
                            chunk_id=chunk_id,
                            document_id=metadata.get("document_id", ""),
                            content=document,
                            distance=distance,
                            metadata=metadata,
                            score=score,
                        )
                    )

            logger.info(
                f"Search in '{domain}' returned {len(search_results)} results "
                f"(query: '{query[:50]}...')"
            )
            return search_results

        except Exception as e:
            logger.error(f"Error searching in collection '{domain}': {e}", exc_info=True)
            raise
        finally:
            # Unload embedder if we created it
            if should_unload and embedder.is_loaded:
                embedder.unload()

    def search_multi_domain(
        self,
        query: str,
        domains: List[str],
        top_k_per_domain: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, List[SearchResult]]:
        """Search across multiple domains.

        Args:
            query: Search query text
            domains: List of domains to search in
            top_k_per_domain: Number of results per domain
            filter_metadata: Optional metadata filters

        Returns:
            Dictionary mapping domain to list of SearchResult objects
        """
        results = {}

        for domain in domains:
            try:
                domain_results = self.search(
                    query=query,
                    domain=domain,
                    top_k=top_k_per_domain,
                    filter_metadata=filter_metadata,
                )
                results[domain] = domain_results
            except Exception as e:
                logger.error(f"Error searching domain '{domain}': {e}")
                results[domain] = []

        return results

    def delete_chunks(self, chunk_ids: List[str], domain: str) -> int:
        """Delete chunks from a domain collection.

        Args:
            chunk_ids: List of chunk IDs to delete
            domain: Domain collection to delete from

        Returns:
            Number of chunks deleted

        Raises:
            ValueError: If domain is not supported
        """
        if not chunk_ids:
            logger.warning("No chunk IDs provided to delete_chunks")
            return 0

        collection = self.get_collection(domain)

        try:
            collection.delete(ids=chunk_ids)
            logger.info(f"Deleted {len(chunk_ids)} chunks from '{domain}' collection")
            return len(chunk_ids)
        except Exception as e:
            logger.error(
                f"Error deleting chunks from collection '{domain}': {e}", exc_info=True
            )
            raise

    def delete_by_document(self, document_id: str, domain: str) -> int:
        """Delete all chunks belonging to a specific document.

        Args:
            document_id: Document ID to delete chunks for
            domain: Domain collection to delete from

        Returns:
            Number of chunks deleted

        Raises:
            ValueError: If domain is not supported
        """
        collection = self.get_collection(domain)

        try:
            # Query to find all chunks with this document_id
            results = collection.get(
                where={"document_id": document_id}, include=["metadatas"]
            )

            if results["ids"]:
                chunk_ids = results["ids"]
                collection.delete(ids=chunk_ids)
                logger.info(
                    f"Deleted {len(chunk_ids)} chunks for document '{document_id}' "
                    f"from '{domain}' collection"
                )
                return len(chunk_ids)
            else:
                logger.info(
                    f"No chunks found for document '{document_id}' in '{domain}' collection"
                )
                return 0

        except Exception as e:
            logger.error(
                f"Error deleting document '{document_id}' from collection '{domain}': {e}",
                exc_info=True,
            )
            raise

    def get_collection_stats(self, domain: str) -> Dict[str, Any]:
        """Get statistics for a domain collection.

        Args:
            domain: Domain to get stats for

        Returns:
            Dictionary with collection statistics

        Raises:
            ValueError: If domain is not supported
        """
        collection = self.get_collection(domain)

        try:
            count = collection.count()
            metadata = collection.metadata

            # Get sample of documents to analyze
            sample_size = min(100, count)
            if count > 0:
                sample = collection.get(limit=sample_size, include=["metadatas"])
                has_code_count = sum(
                    1 for m in sample["metadatas"] if m.get("has_code", False)
                )
                unique_docs = len(set(m.get("document_id", "") for m in sample["metadatas"]))
            else:
                has_code_count = 0
                unique_docs = 0

            stats = {
                "domain": domain,
                "collection_name": self.DOMAIN_COLLECTIONS[domain],
                "total_chunks": count,
                "embedding_model": metadata.get("embedding_model", "unknown"),
                "sample_size": sample_size,
                "chunks_with_code": has_code_count,
                "estimated_documents": unique_docs,
            }

            return stats

        except Exception as e:
            logger.error(
                f"Error getting stats for collection '{domain}': {e}", exc_info=True
            )
            raise

    def get_all_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics for all domain collections.

        Returns:
            Dictionary mapping domain to statistics
        """
        all_stats = {}

        for domain in self.DOMAIN_COLLECTIONS.keys():
            try:
                stats = self.get_collection_stats(domain)
                all_stats[domain] = stats
            except Exception as e:
                logger.error(f"Error getting stats for domain '{domain}': {e}")
                all_stats[domain] = {"error": str(e)}

        return all_stats

    def clear_collection(self, domain: str) -> None:
        """Clear all data from a domain collection.

        Args:
            domain: Domain collection to clear

        Raises:
            ValueError: If domain is not supported
        """
        collection_name = self.DOMAIN_COLLECTIONS.get(domain)
        if not collection_name:
            raise ValueError(
                f"Unsupported domain: {domain}. "
                f"Supported domains: {list(self.DOMAIN_COLLECTIONS.keys())}"
            )

        try:
            # Delete the collection
            self._client.delete_collection(name=collection_name)
            logger.info(f"Deleted collection '{collection_name}' for domain '{domain}'")

            # Recreate the collection
            collection = self._client.create_collection(
                name=collection_name,
                metadata={
                    "domain": domain,
                    "embedding_model": self.DOMAIN_EMBEDDINGS[domain],
                    "description": f"Collection for {domain} domain documents",
                },
            )
            self._collections[domain] = collection
            logger.info(f"Recreated collection '{collection_name}' for domain '{domain}'")

        except Exception as e:
            logger.error(
                f"Error clearing collection for domain '{domain}': {e}", exc_info=True
            )
            raise

    def close(self) -> None:
        """Close the VectorDB client and cleanup resources."""
        logger.info("Closing VectorDBManager...")

        # Clear collection cache
        self._collections.clear()

        # Unload all cached embedders
        self.embedder_factory.clear_cache()

        # Force garbage collection
        gc.collect()

        logger.info("VectorDBManager closed")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

    def __del__(self):
        """Destructor - ensure cleanup."""
        self.close()
