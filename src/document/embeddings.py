"""Embedding model wrappers with lazy loading and memory management.

This module provides a base interface and specialized implementations for
embedding models used in the RAG pipeline. All models support lazy loading
and can be unloaded from memory to respect the 28GB RAM limit.

Models:
- SecureBERT2.0: Cybersecurity-specialized embeddings and reranking
- Qwen2.5-Coder-Shell: Shell/Bash command embeddings
- nomic-embed-text: General-purpose embeddings for Golang, Python, networking
"""

import gc
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingResult:
    """Result from embedding generation."""

    embeddings: np.ndarray  # Shape: (batch_size, embedding_dim)
    model_name: str
    embedding_dim: int
    processing_time_ms: float


@dataclass
class RerankResult:
    """Result from reranking operation."""

    scores: List[float]  # Relevance scores for each document
    ranked_indices: List[int]  # Indices sorted by relevance (descending)
    model_name: str
    processing_time_ms: float


class BaseEmbedder(ABC):
    """Base interface for embedding models.

    All embedding models must implement this interface to ensure consistent
    behavior across different model types. Models support lazy loading and
    explicit unloading for memory management.
    """

    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        max_length: int = 512,
        batch_size: int = 32,
    ):
        """Initialize the embedder.

        Args:
            model_name: HuggingFace model identifier
            device: Device to use ('cuda', 'cpu', or None for auto-detect)
            max_length: Maximum sequence length for tokenization
            batch_size: Batch size for encoding
        """
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size

        # Auto-detect device if not specified
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Model and tokenizer are loaded lazily
        self._model: Optional[torch.nn.Module] = None
        self._tokenizer: Optional[AutoTokenizer] = None
        self._is_loaded = False

        logger.info(
            f"Initialized {self.__class__.__name__} "
            f"(model={model_name}, device={self.device}, max_length={max_length})"
        )

    @property
    def is_loaded(self) -> bool:
        """Check if model is currently loaded in memory."""
        return self._is_loaded

    @property
    @abstractmethod
    def embedding_dimension(self) -> int:
        """Return the embedding dimension for this model."""
        pass

    def load(self) -> None:
        """Load model and tokenizer into memory.

        This method implements lazy loading - the model is only loaded
        when explicitly called or when encode() is first invoked.
        """
        if self._is_loaded:
            logger.debug(f"{self.model_name} already loaded")
            return

        logger.info(f"Loading {self.model_name} into memory...")

        try:
            # Load tokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)

            # Load model
            self._model = AutoModel.from_pretrained(
                self.model_name, trust_remote_code=True
            )
            self._model.to(self.device)
            self._model.eval()  # Set to evaluation mode

            self._is_loaded = True
            logger.info(f"{self.model_name} loaded successfully on {self.device}")

        except Exception as e:
            logger.error(f"Failed to load {self.model_name}: {e}", exc_info=True)
            raise

    def unload(self) -> None:
        """Unload model from memory to free RAM/VRAM.

        Uses explicit deletion and garbage collection to ensure memory
        is released. This is critical for staying within the 28GB limit.
        """
        if not self._is_loaded:
            logger.debug(f"{self.model_name} not loaded, nothing to unload")
            return

        logger.info(f"Unloading {self.model_name} from memory...")

        try:
            # Move to CPU first if on CUDA to free VRAM
            if self.device == "cuda" and self._model is not None:
                self._model.cpu()

            # Delete model and tokenizer
            del self._model
            del self._tokenizer
            self._model = None
            self._tokenizer = None

            # Force garbage collection
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            self._is_loaded = False
            logger.info(f"{self.model_name} unloaded successfully")

        except Exception as e:
            logger.error(f"Error unloading {self.model_name}: {e}", exc_info=True)

    @abstractmethod
    def encode(
        self,
        texts: Union[str, List[str]],
        normalize: bool = True,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode texts into embeddings.

        Args:
            texts: Single text or list of texts to encode
            normalize: Whether to L2-normalize embeddings
            show_progress: Whether to show progress bar for large batches

        Returns:
            Numpy array of embeddings with shape (num_texts, embedding_dim)
        """
        pass

    def __enter__(self):
        """Context manager entry - load model."""
        self.load()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - unload model."""
        self.unload()

    def __del__(self):
        """Destructor - ensure model is unloaded."""
        if self._is_loaded:
            self.unload()


class SecureBERTEmbedder(BaseEmbedder):
    """SecureBERT2.0 embedder for cybersecurity domain.

    Specialized embeddings for cybersecurity content including:
    - Threat analysis and vulnerability descriptions
    - Security-related code and configurations
    - CVE and exploit documentation

    Model: cisco-ai/SecureBERT2.0-cross_encoder
    Base: ModernBERT
    Performance: mAP 0.955, R@1 0.948, NDCG@10 0.986
    Memory: ~600MB
    """

    def __init__(
        self,
        model_name: str = "cisco-ai/SecureBERT2.0-cross_encoder",
        device: Optional[str] = None,
        max_length: int = 512,
        batch_size: int = 32,
    ):
        """Initialize SecureBERT embedder."""
        super().__init__(model_name, device, max_length, batch_size)

    @property
    def embedding_dimension(self) -> int:
        """SecureBERT2.0 uses 768-dimensional embeddings (ModernBERT-base)."""
        return 768

    def encode(
        self,
        texts: Union[str, List[str]],
        normalize: bool = True,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode texts into SecureBERT embeddings.

        Args:
            texts: Single text or list of texts to encode
            normalize: Whether to L2-normalize embeddings
            show_progress: Whether to show progress bar

        Returns:
            Numpy array of embeddings with shape (num_texts, 768)
        """
        # Ensure model is loaded
        if not self._is_loaded:
            self.load()

        # Convert single text to list
        if isinstance(texts, str):
            texts = [texts]

        embeddings_list = []

        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i : i + self.batch_size]

            # Tokenize
            encoded = self._tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )

            # Move to device
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            # Generate embeddings
            with torch.no_grad():
                outputs = self._model(**encoded)
                # Use [CLS] token embedding (first token)
                batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()

            embeddings_list.append(batch_embeddings)

        # Concatenate all batches
        embeddings = np.vstack(embeddings_list)

        # Normalize if requested
        if normalize:
            embeddings = embeddings / np.linalg.norm(
                embeddings, axis=1, keepdims=True
            )

        return embeddings

    def rerank(
        self, query: str, documents: List[str], top_k: Optional[int] = None
    ) -> RerankResult:
        """Rerank documents using cross-encoder scoring.

        This method uses SecureBERT2.0 as a cross-encoder to compute
        relevance scores between the query and each document.

        Args:
            query: Search query
            documents: List of documents to rerank
            top_k: Number of top documents to return (None = all)

        Returns:
            RerankResult with scores and ranked indices
        """
        # Ensure model is loaded
        if not self._is_loaded:
            self.load()

        import time

        start_time = time.time()

        scores = []

        # Score each document against the query
        for doc in documents:
            # Create query-document pair
            encoded = self._tokenizer(
                query,
                doc,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )

            # Move to device
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            # Compute relevance score
            with torch.no_grad():
                outputs = self._model(**encoded)
                # Use [CLS] token logits as relevance score
                score = outputs.last_hidden_state[:, 0, :].mean().item()

            scores.append(score)

        # Rank by score (descending)
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        # Apply top_k if specified
        if top_k is not None:
            ranked_indices = ranked_indices[:top_k]

        processing_time_ms = (time.time() - start_time) * 1000

        return RerankResult(
            scores=scores,
            ranked_indices=ranked_indices,
            model_name=self.model_name,
            processing_time_ms=processing_time_ms,
        )


class QwenShellEmbedder(BaseEmbedder):
    """Qwen2.5-Coder-Shell embedder for Bash/Shell commands.

    Specialized embeddings for shell scripting including:
    - Bash commands and scripts
    - Shell utilities and tools
    - Unix/Linux command documentation

    Model: tripathysagar/Qwen2.5-Coder-196M-Shell
    Base: Qwen2.5-Coder-196M
    Memory: ~400MB
    """

    def __init__(
        self,
        model_name: str = "tripathysagar/Qwen2.5-Coder-196M-Shell",
        device: Optional[str] = None,
        max_length: int = 512,
        batch_size: int = 32,
    ):
        """Initialize Qwen Shell embedder."""
        super().__init__(model_name, device, max_length, batch_size)

    @property
    def embedding_dimension(self) -> int:
        """Qwen2.5-Coder-196M uses 768-dimensional embeddings."""
        return 768

    def encode(
        self,
        texts: Union[str, List[str]],
        normalize: bool = True,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode texts into Qwen Shell embeddings.

        Args:
            texts: Single text or list of texts to encode
            normalize: Whether to L2-normalize embeddings
            show_progress: Whether to show progress bar

        Returns:
            Numpy array of embeddings with shape (num_texts, 768)
        """
        # Ensure model is loaded
        if not self._is_loaded:
            self.load()

        # Convert single text to list
        if isinstance(texts, str):
            texts = [texts]

        embeddings_list = []

        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i : i + self.batch_size]

            # Tokenize
            encoded = self._tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )

            # Move to device
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            # Generate embeddings
            with torch.no_grad():
                outputs = self._model(**encoded)
                # Mean pooling over sequence
                attention_mask = encoded["attention_mask"]
                token_embeddings = outputs.last_hidden_state
                input_mask_expanded = (
                    attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                )
                batch_embeddings = (
                    torch.sum(token_embeddings * input_mask_expanded, 1)
                    / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                ).cpu().numpy()

            embeddings_list.append(batch_embeddings)

        # Concatenate all batches
        embeddings = np.vstack(embeddings_list)

        # Normalize if requested
        if normalize:
            embeddings = embeddings / np.linalg.norm(
                embeddings, axis=1, keepdims=True
            )

        return embeddings


class NomicEmbedder(BaseEmbedder):
    """nomic-embed-text embedder for general-purpose embeddings.

    General-purpose embeddings suitable for:
    - Golang code and documentation
    - Python code (non-security)
    - Networking documentation
    - General technical content

    Model: nomic-ai/nomic-embed-text-v1
    Memory: ~550MB
    """

    def __init__(
        self,
        model_name: str = "nomic-ai/nomic-embed-text-v1",
        device: Optional[str] = None,
        max_length: int = 512,
        batch_size: int = 32,
    ):
        """Initialize Nomic embedder."""
        super().__init__(model_name, device, max_length, batch_size)

    @property
    def embedding_dimension(self) -> int:
        """nomic-embed-text uses 768-dimensional embeddings."""
        return 768

    def encode(
        self,
        texts: Union[str, List[str]],
        normalize: bool = True,
        show_progress: bool = False,
    ) -> np.ndarray:
        """Encode texts into Nomic embeddings.

        Args:
            texts: Single text or list of texts to encode
            normalize: Whether to L2-normalize embeddings
            show_progress: Whether to show progress bar

        Returns:
            Numpy array of embeddings with shape (num_texts, 768)
        """
        # Ensure model is loaded
        if not self._is_loaded:
            self.load()

        # Convert single text to list
        if isinstance(texts, str):
            texts = [texts]

        embeddings_list = []

        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i : i + self.batch_size]

            # Tokenize
            encoded = self._tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )

            # Move to device
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            # Generate embeddings
            with torch.no_grad():
                outputs = self._model(**encoded)
                # Mean pooling over sequence
                attention_mask = encoded["attention_mask"]
                token_embeddings = outputs.last_hidden_state
                input_mask_expanded = (
                    attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                )
                batch_embeddings = (
                    torch.sum(token_embeddings * input_mask_expanded, 1)
                    / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                ).cpu().numpy()

            embeddings_list.append(batch_embeddings)

        # Concatenate all batches
        embeddings = np.vstack(embeddings_list)

        # Normalize if requested
        if normalize:
            embeddings = embeddings / np.linalg.norm(
                embeddings, axis=1, keepdims=True
            )

        return embeddings


class EmbedderFactory:
    """Factory for creating embedding model instances with lazy loading.

    This factory implements the factory pattern to create embedders on-demand
    and manages their lifecycle to respect memory constraints.
    """

    # Mapping of domain to embedder class
    DOMAIN_TO_EMBEDDER = {
        "cybersecurity": SecureBERTEmbedder,
        "bash": QwenShellEmbedder,
        "shell": QwenShellEmbedder,
        "golang": NomicEmbedder,
        "python": NomicEmbedder,
        "networking": NomicEmbedder,
        "general": NomicEmbedder,
    }

    # Mapping of embedder type to model name
    EMBEDDER_MODELS = {
        "securebert": "cisco-ai/SecureBERT2.0-cross_encoder",
        "qwen-shell": "tripathysagar/Qwen2.5-Coder-196M-Shell",
        "nomic": "nomic-ai/nomic-embed-text-v1",
    }

    def __init__(self, device: Optional[str] = None):
        """Initialize the factory.

        Args:
            device: Device to use for all models ('cuda', 'cpu', or None for auto)
        """
        self.device = device
        self._cache: dict[str, BaseEmbedder] = {}
        logger.info(f"EmbedderFactory initialized (device={device})")

    def create_embedder(
        self, domain: str, cache: bool = True
    ) -> BaseEmbedder:
        """Create an embedder for the specified domain.

        Args:
            domain: Technical domain (cybersecurity, bash, golang, etc.)
            cache: Whether to cache the embedder instance

        Returns:
            Embedder instance (not loaded yet - use lazy loading)

        Raises:
            ValueError: If domain is not supported
        """
        if domain not in self.DOMAIN_TO_EMBEDDER:
            raise ValueError(
                f"Unsupported domain: {domain}. "
                f"Supported domains: {list(self.DOMAIN_TO_EMBEDDER.keys())}"
            )

        # Check cache
        if cache and domain in self._cache:
            logger.debug(f"Returning cached embedder for domain: {domain}")
            return self._cache[domain]

        # Create new embedder
        embedder_class = self.DOMAIN_TO_EMBEDDER[domain]
        embedder = embedder_class(device=self.device)

        # Cache if requested
        if cache:
            self._cache[domain] = embedder

        logger.info(f"Created {embedder_class.__name__} for domain: {domain}")
        return embedder

    def create_embedder_by_type(
        self, embedder_type: str, cache: bool = True
    ) -> BaseEmbedder:
        """Create an embedder by type name.

        Args:
            embedder_type: Type of embedder (securebert, qwen-shell, nomic)
            cache: Whether to cache the embedder instance

        Returns:
            Embedder instance (not loaded yet - use lazy loading)

        Raises:
            ValueError: If embedder type is not supported
        """
        if embedder_type not in self.EMBEDDER_MODELS:
            raise ValueError(
                f"Unsupported embedder type: {embedder_type}. "
                f"Supported types: {list(self.EMBEDDER_MODELS.keys())}"
            )

        # Check cache
        if cache and embedder_type in self._cache:
            logger.debug(f"Returning cached embedder for type: {embedder_type}")
            return self._cache[embedder_type]

        # Create embedder based on type
        model_name = self.EMBEDDER_MODELS[embedder_type]

        if embedder_type == "securebert":
            embedder = SecureBERTEmbedder(model_name=model_name, device=self.device)
        elif embedder_type == "qwen-shell":
            embedder = QwenShellEmbedder(model_name=model_name, device=self.device)
        elif embedder_type == "nomic":
            embedder = NomicEmbedder(model_name=model_name, device=self.device)
        else:
            raise ValueError(f"Unknown embedder type: {embedder_type}")

        # Cache if requested
        if cache:
            self._cache[embedder_type] = embedder

        logger.info(f"Created {embedder.__class__.__name__} (type={embedder_type})")
        return embedder

    def unload_all(self) -> None:
        """Unload all cached embedders from memory."""
        logger.info("Unloading all cached embedders...")
        for domain, embedder in self._cache.items():
            if embedder.is_loaded:
                embedder.unload()
        logger.info(f"Unloaded {len(self._cache)} embedders")

    def clear_cache(self) -> None:
        """Clear the embedder cache and unload all models."""
        self.unload_all()
        self._cache.clear()
        logger.info("Embedder cache cleared")

    def get_cached_embedders(self) -> dict[str, BaseEmbedder]:
        """Get all cached embedders."""
        return self._cache.copy()
