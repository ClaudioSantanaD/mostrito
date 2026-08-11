"""Unit tests for embedding model wrappers.

Tests cover:
- Base interface compliance
- Lazy loading behavior
- Memory management (load/unload)
- Encoding functionality
- Factory pattern
- Reranking (SecureBERT)
"""

import gc
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import torch

from src.document.embeddings import (
    BaseEmbedder,
    EmbedderFactory,
    EmbeddingResult,
    NomicEmbedder,
    QwenShellEmbedder,
    RerankResult,
    SecureBERTEmbedder,
)


class TestBaseEmbedder(unittest.TestCase):
    """Test the BaseEmbedder interface."""

    def test_base_embedder_is_abstract(self):
        """BaseEmbedder cannot be instantiated directly."""
        with self.assertRaises(TypeError):
            BaseEmbedder("test-model")

    def test_device_auto_detection(self):
        """Device is auto-detected when not specified."""
        embedder = NomicEmbedder()
        self.assertIn(embedder.device, ["cuda", "cpu"])

    def test_device_explicit_cpu(self):
        """Device can be explicitly set to CPU."""
        embedder = NomicEmbedder(device="cpu")
        self.assertEqual(embedder.device, "cpu")

    def test_initial_state_not_loaded(self):
        """Embedder starts in unloaded state."""
        embedder = NomicEmbedder()
        self.assertFalse(embedder.is_loaded)
        self.assertIsNone(embedder._model)
        self.assertIsNone(embedder._tokenizer)


class TestLazyLoading(unittest.TestCase):
    """Test lazy loading behavior."""

    @patch("src.document.embeddings.AutoModel")
    @patch("src.document.embeddings.AutoTokenizer")
    def test_model_not_loaded_on_init(self, mock_tokenizer, mock_model):
        """Model is not loaded during initialization."""
        embedder = NomicEmbedder()
        mock_model.from_pretrained.assert_not_called()
        mock_tokenizer.from_pretrained.assert_not_called()

    @patch("src.document.embeddings.AutoModel")
    @patch("src.document.embeddings.AutoTokenizer")
    def test_model_loaded_on_first_encode(self, mock_tokenizer, mock_model):
        """Model is loaded on first encode() call."""
        # Setup mocks
        mock_tokenizer_instance = MagicMock()
        mock_tokenizer.from_pretrained.return_value = mock_tokenizer_instance

        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance
        mock_model.from_pretrained.return_value = mock_model_instance

        # Mock tokenizer output
        mock_tokenizer_instance.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

        # Mock model output
        mock_output = MagicMock()
        mock_output.last_hidden_state = torch.randn(1, 3, 768)
        mock_model_instance.return_value = mock_output

        embedder = NomicEmbedder()
        self.assertFalse(embedder.is_loaded)

        # First encode should trigger loading
        embedder.encode("test text")

        self.assertTrue(embedder.is_loaded)
        mock_model.from_pretrained.assert_called_once()
        mock_tokenizer.from_pretrained.assert_called_once()

    @patch("src.document.embeddings.AutoModel")
    @patch("src.document.embeddings.AutoTokenizer")
    def test_explicit_load(self, mock_tokenizer, mock_model):
        """Model can be explicitly loaded."""
        mock_tokenizer_instance = MagicMock()
        mock_tokenizer.from_pretrained.return_value = mock_tokenizer_instance

        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance
        mock_model.from_pretrained.return_value = mock_model_instance

        embedder = NomicEmbedder()
        embedder.load()

        self.assertTrue(embedder.is_loaded)
        mock_model.from_pretrained.assert_called_once()

    @patch("src.document.embeddings.AutoModel")
    @patch("src.document.embeddings.AutoTokenizer")
    def test_load_idempotent(self, mock_tokenizer, mock_model):
        """Calling load() multiple times only loads once."""
        mock_tokenizer_instance = MagicMock()
        mock_tokenizer.from_pretrained.return_value = mock_tokenizer_instance

        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance
        mock_model.from_pretrained.return_value = mock_model_instance

        embedder = NomicEmbedder()
        embedder.load()
        embedder.load()
        embedder.load()

        # Should only load once
        self.assertEqual(mock_model.from_pretrained.call_count, 1)


class TestMemoryManagement(unittest.TestCase):
    """Test memory management (load/unload)."""

    @patch("src.document.embeddings.AutoModel")
    @patch("src.document.embeddings.AutoTokenizer")
    @patch("src.document.embeddings.gc.collect")
    def test_unload_frees_memory(self, mock_gc, mock_tokenizer, mock_model):
        """Unload properly frees memory."""
        mock_tokenizer_instance = MagicMock()
        mock_tokenizer.from_pretrained.return_value = mock_tokenizer_instance

        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance
        mock_model_instance.cpu.return_value = mock_model_instance
        mock_model.from_pretrained.return_value = mock_model_instance

        embedder = NomicEmbedder()
        embedder.load()
        self.assertTrue(embedder.is_loaded)

        embedder.unload()

        self.assertFalse(embedder.is_loaded)
        self.assertIsNone(embedder._model)
        self.assertIsNone(embedder._tokenizer)
        mock_gc.assert_called_once()

    @patch("src.document.embeddings.AutoModel")
    @patch("src.document.embeddings.AutoTokenizer")
    def test_context_manager_loads_and_unloads(self, mock_tokenizer, mock_model):
        """Context manager properly loads and unloads model."""
        mock_tokenizer_instance = MagicMock()
        mock_tokenizer.from_pretrained.return_value = mock_tokenizer_instance

        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance
        mock_model_instance.cpu.return_value = mock_model_instance
        mock_model.from_pretrained.return_value = mock_model_instance

        embedder = NomicEmbedder()

        with embedder:
            self.assertTrue(embedder.is_loaded)

        self.assertFalse(embedder.is_loaded)

    @patch("src.document.embeddings.torch.cuda.is_available")
    @patch("src.document.embeddings.torch.cuda.empty_cache")
    @patch("src.document.embeddings.AutoModel")
    @patch("src.document.embeddings.AutoTokenizer")
    def test_unload_clears_cuda_cache(
        self, mock_tokenizer, mock_model, mock_empty_cache, mock_cuda_available
    ):
        """Unload clears CUDA cache when using GPU."""
        mock_cuda_available.return_value = True

        mock_tokenizer_instance = MagicMock()
        mock_tokenizer.from_pretrained.return_value = mock_tokenizer_instance

        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance
        mock_model_instance.cpu.return_value = mock_model_instance
        mock_model.from_pretrained.return_value = mock_model_instance

        embedder = NomicEmbedder(device="cuda")
        embedder.load()
        embedder.unload()

        mock_empty_cache.assert_called_once()


class TestSecureBERTEmbedder(unittest.TestCase):
    """Test SecureBERT embedder."""

    def test_embedding_dimension(self):
        """SecureBERT has 768-dimensional embeddings."""
        embedder = SecureBERTEmbedder()
        self.assertEqual(embedder.embedding_dimension, 768)

    def test_default_model_name(self):
        """SecureBERT uses correct default model."""
        embedder = SecureBERTEmbedder()
        self.assertEqual(embedder.model_name, "cisco-ai/SecureBERT2.0-cross_encoder")

    @patch("src.document.embeddings.AutoModel")
    @patch("src.document.embeddings.AutoTokenizer")
    def test_encode_single_text(self, mock_tokenizer, mock_model):
        """Encode single text returns correct shape."""
        mock_tokenizer_instance = MagicMock()
        mock_tokenizer.from_pretrained.return_value = mock_tokenizer_instance

        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance
        mock_model.from_pretrained.return_value = mock_model_instance

        # Mock tokenizer output
        mock_tokenizer_instance.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

        # Mock model output (CLS token embedding)
        mock_output = MagicMock()
        mock_output.last_hidden_state = torch.randn(1, 3, 768)
        mock_model_instance.return_value = mock_output

        embedder = SecureBERTEmbedder()
        result = embedder.encode("SQL injection vulnerability")

        self.assertEqual(result.shape, (1, 768))
        self.assertIsInstance(result, np.ndarray)

    @patch("src.document.embeddings.AutoModel")
    @patch("src.document.embeddings.AutoTokenizer")
    def test_encode_batch(self, mock_tokenizer, mock_model):
        """Encode batch of texts returns correct shape."""
        mock_tokenizer_instance = MagicMock()
        mock_tokenizer.from_pretrained.return_value = mock_tokenizer_instance

        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance
        mock_model.from_pretrained.return_value = mock_model_instance

        # Mock tokenizer output
        mock_tokenizer_instance.return_value = {
            "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
            "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 1], [1, 1, 1]]),
        }

        # Mock model output
        mock_output = MagicMock()
        mock_output.last_hidden_state = torch.randn(3, 3, 768)
        mock_model_instance.return_value = mock_output

        embedder = SecureBERTEmbedder()
        texts = ["CVE-2023-1234", "XSS attack", "Buffer overflow"]
        result = embedder.encode(texts)

        self.assertEqual(result.shape, (3, 768))

    @patch("src.document.embeddings.AutoModel")
    @patch("src.document.embeddings.AutoTokenizer")
    def test_rerank(self, mock_tokenizer, mock_model):
        """Rerank returns scores and ranked indices."""
        mock_tokenizer_instance = MagicMock()
        mock_tokenizer.from_pretrained.return_value = mock_tokenizer_instance

        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance
        mock_model.from_pretrained.return_value = mock_model_instance

        # Mock tokenizer output
        mock_tokenizer_instance.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

        # Mock model output with different scores
        mock_output = MagicMock()
        mock_output.last_hidden_state = torch.randn(1, 3, 768)
        mock_model_instance.return_value = mock_output

        embedder = SecureBERTEmbedder()
        embedder.load()

        query = "SQL injection"
        documents = ["Doc about SQL", "Doc about XSS", "Doc about CSRF"]

        result = embedder.rerank(query, documents)

        self.assertIsInstance(result, RerankResult)
        self.assertEqual(len(result.scores), 3)
        self.assertEqual(len(result.ranked_indices), 3)
        self.assertGreater(result.processing_time_ms, 0)


class TestQwenShellEmbedder(unittest.TestCase):
    """Test Qwen Shell embedder."""

    def test_embedding_dimension(self):
        """Qwen Shell has 768-dimensional embeddings."""
        embedder = QwenShellEmbedder()
        self.assertEqual(embedder.embedding_dimension, 768)

    def test_default_model_name(self):
        """Qwen Shell uses correct default model."""
        embedder = QwenShellEmbedder()
        self.assertEqual(embedder.model_name, "tripathysagar/Qwen2.5-Coder-196M-Shell")


class TestNomicEmbedder(unittest.TestCase):
    """Test Nomic embedder."""

    def test_embedding_dimension(self):
        """Nomic has 768-dimensional embeddings."""
        embedder = NomicEmbedder()
        self.assertEqual(embedder.embedding_dimension, 768)

    def test_default_model_name(self):
        """Nomic uses correct default model."""
        embedder = NomicEmbedder()
        self.assertEqual(embedder.model_name, "nomic-ai/nomic-embed-text-v1")


class TestEmbedderFactory(unittest.TestCase):
    """Test the EmbedderFactory."""

    def test_create_embedder_by_domain_cybersecurity(self):
        """Factory creates SecureBERT for cybersecurity domain."""
        factory = EmbedderFactory()
        embedder = factory.create_embedder("cybersecurity")
        self.assertIsInstance(embedder, SecureBERTEmbedder)

    def test_create_embedder_by_domain_bash(self):
        """Factory creates Qwen Shell for bash domain."""
        factory = EmbedderFactory()
        embedder = factory.create_embedder("bash")
        self.assertIsInstance(embedder, QwenShellEmbedder)

    def test_create_embedder_by_domain_golang(self):
        """Factory creates Nomic for golang domain."""
        factory = EmbedderFactory()
        embedder = factory.create_embedder("golang")
        self.assertIsInstance(embedder, NomicEmbedder)

    def test_create_embedder_by_domain_python(self):
        """Factory creates Nomic for python domain."""
        factory = EmbedderFactory()
        embedder = factory.create_embedder("python")
        self.assertIsInstance(embedder, NomicEmbedder)

    def test_create_embedder_by_domain_networking(self):
        """Factory creates Nomic for networking domain."""
        factory = EmbedderFactory()
        embedder = factory.create_embedder("networking")
        self.assertIsInstance(embedder, NomicEmbedder)

    def test_create_embedder_invalid_domain(self):
        """Factory raises error for invalid domain."""
        factory = EmbedderFactory()
        with self.assertRaises(ValueError):
            factory.create_embedder("invalid_domain")

    def test_create_embedder_by_type_securebert(self):
        """Factory creates SecureBERT by type."""
        factory = EmbedderFactory()
        embedder = factory.create_embedder_by_type("securebert")
        self.assertIsInstance(embedder, SecureBERTEmbedder)

    def test_create_embedder_by_type_qwen_shell(self):
        """Factory creates Qwen Shell by type."""
        factory = EmbedderFactory()
        embedder = factory.create_embedder_by_type("qwen-shell")
        self.assertIsInstance(embedder, QwenShellEmbedder)

    def test_create_embedder_by_type_nomic(self):
        """Factory creates Nomic by type."""
        factory = EmbedderFactory()
        embedder = factory.create_embedder_by_type("nomic")
        self.assertIsInstance(embedder, NomicEmbedder)

    def test_create_embedder_invalid_type(self):
        """Factory raises error for invalid type."""
        factory = EmbedderFactory()
        with self.assertRaises(ValueError):
            factory.create_embedder_by_type("invalid_type")

    def test_factory_caching(self):
        """Factory caches embedder instances."""
        factory = EmbedderFactory()
        embedder1 = factory.create_embedder("cybersecurity", cache=True)
        embedder2 = factory.create_embedder("cybersecurity", cache=True)
        self.assertIs(embedder1, embedder2)

    def test_factory_no_caching(self):
        """Factory creates new instances when caching disabled."""
        factory = EmbedderFactory()
        embedder1 = factory.create_embedder("cybersecurity", cache=False)
        embedder2 = factory.create_embedder("cybersecurity", cache=False)
        self.assertIsNot(embedder1, embedder2)

    @patch("src.document.embeddings.AutoModel")
    @patch("src.document.embeddings.AutoTokenizer")
    def test_unload_all(self, mock_tokenizer, mock_model):
        """Factory unloads all cached embedders."""
        mock_tokenizer_instance = MagicMock()
        mock_tokenizer.from_pretrained.return_value = mock_tokenizer_instance

        mock_model_instance = MagicMock()
        mock_model_instance.to.return_value = mock_model_instance
        mock_model_instance.cpu.return_value = mock_model_instance
        mock_model.from_pretrained.return_value = mock_model_instance

        factory = EmbedderFactory()
        embedder1 = factory.create_embedder("cybersecurity")
        embedder2 = factory.create_embedder("bash")

        embedder1.load()
        embedder2.load()

        self.assertTrue(embedder1.is_loaded)
        self.assertTrue(embedder2.is_loaded)

        factory.unload_all()

        self.assertFalse(embedder1.is_loaded)
        self.assertFalse(embedder2.is_loaded)

    def test_clear_cache(self):
        """Factory clears cache."""
        factory = EmbedderFactory()
        factory.create_embedder("cybersecurity")
        factory.create_embedder("bash")

        self.assertEqual(len(factory._cache), 2)

        factory.clear_cache()

        self.assertEqual(len(factory._cache), 0)


if __name__ == "__main__":
    unittest.main()
