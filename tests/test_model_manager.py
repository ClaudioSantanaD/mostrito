"""Unit tests for ModelManager."""

import asyncio
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.resource.model_manager import ModelManager, ModelStats
from src.resource.monitor import ResourceMonitor


class MockOllamaClient:
    """Mock Ollama client for testing."""

    def __init__(self):
        self.loaded_models = set()
        self.load_model = AsyncMock(side_effect=self._load_model)
        self.unload_model = AsyncMock(side_effect=self._unload_model)

    async def _load_model(self, model_name: str) -> bool:
        """Mock load model."""
        self.loaded_models.add(model_name)
        return True

    async def _unload_model(self, model_name: str):
        """Mock unload model."""
        self.loaded_models.discard(model_name)


@pytest.fixture
def mock_ollama_client():
    """Fixture for mock Ollama client."""
    return MockOllamaClient()


@pytest.fixture
def resource_monitor():
    """Fixture for ResourceMonitor."""
    return ResourceMonitor(max_ram_gb=28)


@pytest.fixture
def model_manager(mock_ollama_client, resource_monitor):
    """Fixture for ModelManager."""
    return ModelManager(
        ollama_client=mock_ollama_client,
        resource_monitor=resource_monitor,
        max_ram_gb=28,
        idle_timeout_minutes=5,
        enable_dynamic_loading=True,
        unload_strategy="lru",
    )


class TestModelManager:
    """Test suite for ModelManager class."""

    @pytest.mark.asyncio
    async def test_load_model_success(self, model_manager, mock_ollama_client):
        """Test successful model loading."""
        success = await model_manager.load_model("redsage-qwen3-8b-q8_0")
        
        assert success is True
        assert model_manager.current_model == "redsage-qwen3-8b-q8_0"
        assert "redsage-qwen3-8b-q8_0" in model_manager.model_last_used
        assert model_manager.model_load_count["redsage-qwen3-8b-q8_0"] == 1
        mock_ollama_client.load_model.assert_called_once_with("redsage-qwen3-8b-q8_0")

    @pytest.mark.asyncio
    async def test_load_model_already_loaded(self, model_manager):
        """Test loading a model that's already loaded doesn't reload."""
        await model_manager.load_model("redsage-qwen3-8b-q8_0")
        
        # Load again
        success = await model_manager.load_model("redsage-qwen3-8b-q8_0")
        
        assert success is True
        assert model_manager.model_load_count["redsage-qwen3-8b-q8_0"] == 1  # Not incremented

    @pytest.mark.asyncio
    async def test_load_model_switches_models(self, model_manager, mock_ollama_client):
        """Test loading a different model unloads the current one."""
        # Load first model
        await model_manager.load_model("redsage-qwen3-8b-q8_0")
        assert model_manager.current_model == "redsage-qwen3-8b-q8_0"
        
        # Load second model
        await model_manager.load_model("llama-3.1-8b-golang-coder-q8_0")
        
        assert model_manager.current_model == "llama-3.1-8b-golang-coder-q8_0"
        # First model should be unloaded
        mock_ollama_client.unload_model.assert_called_with("redsage-qwen3-8b-q8_0")

    @pytest.mark.asyncio
    async def test_load_model_insufficient_ram(self, model_manager, resource_monitor):
        """Test loading model with insufficient RAM fails."""
        # Mock insufficient RAM
        with patch.object(resource_monitor, "can_load_model", return_value=False):
            success = await model_manager.load_model("redsage-qwen3-8b-q8_0")
            assert success is False

    @pytest.mark.asyncio
    async def test_unload_model(self, model_manager, mock_ollama_client):
        """Test unloading a model."""
        # Load model first
        await model_manager.load_model("redsage-qwen3-8b-q8_0")
        
        # Unload it
        await model_manager.unload_model("redsage-qwen3-8b-q8_0")
        
        assert model_manager.current_model is None
        mock_ollama_client.unload_model.assert_called_with("redsage-qwen3-8b-q8_0")

    @pytest.mark.asyncio
    async def test_unload_model_none_unloads_current(self, model_manager, mock_ollama_client):
        """Test unloading with None unloads current model."""
        # Load model first
        await model_manager.load_model("redsage-qwen3-8b-q8_0")
        
        # Unload with None
        await model_manager.unload_model(None)
        
        assert model_manager.current_model is None
        mock_ollama_client.unload_model.assert_called_with("redsage-qwen3-8b-q8_0")

    @pytest.mark.asyncio
    async def test_unload_model_no_current(self, model_manager, mock_ollama_client):
        """Test unloading when no model is loaded doesn't error."""
        await model_manager.unload_model(None)
        # Should not raise error
        mock_ollama_client.unload_model.assert_not_called()

    @pytest.mark.asyncio
    async def test_ensure_model_loaded_already_loaded(self, model_manager):
        """Test ensure_model_loaded when model is already loaded."""
        await model_manager.load_model("redsage-qwen3-8b-q8_0")
        
        success = await model_manager.ensure_model_loaded("redsage-qwen3-8b-q8_0")
        
        assert success is True
        assert model_manager.current_model == "redsage-qwen3-8b-q8_0"

    @pytest.mark.asyncio
    async def test_ensure_model_loaded_not_loaded(self, model_manager):
        """Test ensure_model_loaded loads model when not loaded."""
        success = await model_manager.ensure_model_loaded("redsage-qwen3-8b-q8_0")
        
        assert success is True
        assert model_manager.current_model == "redsage-qwen3-8b-q8_0"

    @pytest.mark.asyncio
    async def test_ensure_model_loaded_dynamic_loading_disabled(self, model_manager):
        """Test ensure_model_loaded fails when dynamic loading disabled."""
        model_manager.enable_dynamic_loading = False
        
        success = await model_manager.ensure_model_loaded("redsage-qwen3-8b-q8_0")
        
        assert success is False

    @pytest.mark.asyncio
    async def test_ensure_model_loaded_switches_models(self, model_manager):
        """Test ensure_model_loaded switches from one model to another."""
        await model_manager.load_model("redsage-qwen3-8b-q8_0")
        
        success = await model_manager.ensure_model_loaded("llama-3.1-8b-golang-coder-q8_0")
        
        assert success is True
        assert model_manager.current_model == "llama-3.1-8b-golang-coder-q8_0"

    @pytest.mark.asyncio
    async def test_get_model_stats(self, model_manager):
        """Test getting model statistics."""
        # Load and use a model
        await model_manager.load_model("redsage-qwen3-8b-q8_0")
        
        stats = model_manager.get_model_stats()
        
        assert "redsage-qwen3-8b-q8_0" in stats
        model_stat = stats["redsage-qwen3-8b-q8_0"]
        assert isinstance(model_stat, ModelStats)
        assert model_stat.model_name == "redsage-qwen3-8b-q8_0"
        assert model_stat.load_count == 1
        assert model_stat.is_loaded is True

    @pytest.mark.asyncio
    async def test_get_model_stats_multiple_models(self, model_manager):
        """Test getting stats for multiple models."""
        await model_manager.load_model("redsage-qwen3-8b-q8_0")
        await model_manager.load_model("llama-3.1-8b-golang-coder-q8_0")
        
        stats = model_manager.get_model_stats()
        
        assert len(stats) == 2
        assert "redsage-qwen3-8b-q8_0" in stats
        assert "llama-3.1-8b-golang-coder-q8_0" in stats
        
        # Only the second model should be loaded
        assert stats["redsage-qwen3-8b-q8_0"].is_loaded is False
        assert stats["llama-3.1-8b-golang-coder-q8_0"].is_loaded is True

    def test_get_lru_model(self, model_manager):
        """Test getting least recently used model."""
        assert model_manager.get_lru_model() is None
        
        # Add models in order
        model_manager._update_last_used("model1")
        model_manager._update_last_used("model2")
        model_manager._update_last_used("model3")
        
        # model1 should be LRU
        assert model_manager.get_lru_model() == "model1"

    def test_get_lru_model_after_update(self, model_manager):
        """Test LRU model changes after updating usage."""
        model_manager._update_last_used("model1")
        model_manager._update_last_used("model2")
        
        # Update model1 (moves to end)
        model_manager._update_last_used("model1")
        
        # model2 should now be LRU
        assert model_manager.get_lru_model() == "model2"

    def test_get_idle_time(self, model_manager):
        """Test getting idle time for a model."""
        assert model_manager.get_idle_time("nonexistent") is None
        
        model_manager._update_last_used("test-model")
        idle_time = model_manager.get_idle_time("test-model")
        
        assert isinstance(idle_time, timedelta)
        assert idle_time.total_seconds() < 1  # Should be very recent

    @pytest.mark.asyncio
    async def test_cleanup_inactive_models_no_inactive(self, model_manager):
        """Test cleanup when no models are inactive."""
        await model_manager.load_model("redsage-qwen3-8b-q8_0")
        
        await model_manager.cleanup_inactive_models()
        
        # Model should still be loaded (not idle long enough)
        assert model_manager.current_model == "redsage-qwen3-8b-q8_0"

    @pytest.mark.asyncio
    async def test_cleanup_inactive_models_with_inactive(self, model_manager):
        """Test cleanup unloads inactive models."""
        await model_manager.load_model("redsage-qwen3-8b-q8_0")
        
        # Manually set last_used to old time
        old_time = datetime.now() - timedelta(minutes=10)
        model_manager.model_last_used["redsage-qwen3-8b-q8_0"] = old_time
        
        await model_manager.cleanup_inactive_models()
        
        # Model should be unloaded
        assert model_manager.current_model is None

    @pytest.mark.asyncio
    async def test_cleanup_inactive_models_disabled(self, model_manager):
        """Test cleanup respects dynamic loading disabled flag."""
        model_manager.enable_dynamic_loading = False
        await model_manager.load_model("redsage-qwen3-8b-q8_0")
        
        # Set old time
        old_time = datetime.now() - timedelta(minutes=10)
        model_manager.model_last_used["redsage-qwen3-8b-q8_0"] = old_time
        
        await model_manager.cleanup_inactive_models()
        
        # Model should still be loaded (cleanup disabled)
        assert model_manager.current_model == "redsage-qwen3-8b-q8_0"

    @pytest.mark.asyncio
    async def test_start_stop_cleanup_task(self, model_manager):
        """Test starting and stopping cleanup task."""
        await model_manager.start_cleanup_task()
        assert model_manager._running is True
        assert model_manager._cleanup_task is not None
        
        await model_manager.stop_cleanup_task()
        assert model_manager._running is False

    @pytest.mark.asyncio
    async def test_context_manager(self, model_manager):
        """Test using ModelManager as async context manager."""
        async with model_manager as mgr:
            assert mgr._running is True
            assert mgr._cleanup_task is not None
        
        assert model_manager._running is False

    @pytest.mark.asyncio
    async def test_load_count_increments(self, model_manager):
        """Test that load count increments on each load."""
        await model_manager.load_model("redsage-qwen3-8b-q8_0")
        assert model_manager.model_load_count["redsage-qwen3-8b-q8_0"] == 1
        
        # Unload and reload
        await model_manager.unload_model()
        await model_manager.load_model("redsage-qwen3-8b-q8_0")
        
        assert model_manager.model_load_count["redsage-qwen3-8b-q8_0"] == 2

    @pytest.mark.asyncio
    async def test_usage_time_tracking(self, model_manager):
        """Test that usage time is tracked correctly."""
        await model_manager.load_model("redsage-qwen3-8b-q8_0")
        
        # Wait a bit
        await asyncio.sleep(0.2)
        
        await model_manager.unload_model()
        
        # Should have some usage time
        assert "redsage-qwen3-8b-q8_0" in model_manager.model_usage_time
        assert model_manager.model_usage_time["redsage-qwen3-8b-q8_0"] > 0

    @pytest.mark.asyncio
    async def test_resource_monitor_integration(self, model_manager, resource_monitor):
        """Test integration with ResourceMonitor."""
        await model_manager.load_model("redsage-qwen3-8b-q8_0")
        
        # Check that model is registered in resource monitor
        loaded_models = resource_monitor.get_loaded_models_memory()
        assert "redsage-qwen3-8b-q8_0" in loaded_models
        
        await model_manager.unload_model()
        
        # Check that model is unregistered
        loaded_models = resource_monitor.get_loaded_models_memory()
        assert "redsage-qwen3-8b-q8_0" not in loaded_models
