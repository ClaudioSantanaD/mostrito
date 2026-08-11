"""Unit tests for ResourceMonitor."""

import pytest
from src.resource.monitor import ResourceMonitor


class TestResourceMonitor:
    """Test suite for ResourceMonitor class."""

    def test_get_current_ram_usage(self):
        """Test getting current RAM usage."""
        monitor = ResourceMonitor()
        ram_usage = monitor.get_current_ram_usage()
        assert isinstance(ram_usage, float)
        assert ram_usage > 0  # Process should use some RAM

    def test_get_system_ram_usage(self):
        """Test getting system RAM usage."""
        monitor = ResourceMonitor()
        system_ram = monitor.get_system_ram_usage()
        assert isinstance(system_ram, float)
        assert system_ram > 0

    def test_get_system_ram_percent(self):
        """Test getting system RAM percentage."""
        monitor = ResourceMonitor()
        ram_percent = monitor.get_system_ram_percent()
        assert isinstance(ram_percent, float)
        assert 0 <= ram_percent <= 100

    def test_estimate_model_memory_unknown_model(self):
        """Test memory estimation fallback for unknown models."""
        monitor = ResourceMonitor()
        # Should return default 8.0GB for unknown models
        assert monitor.estimate_model_memory("unknown-model") == 8.0

    def test_estimate_model_memory_partial_match(self):
        """Test memory estimation with partial name match (without quantization suffix)."""
        monitor = ResourceMonitor()
        # Should match base name without -q8_0 suffix
        assert monitor.estimate_model_memory("redsage-qwen3-8b") == 8.5

    def test_check_ram_limit_under_limit(self):
        """Test RAM limit check when under limit."""
        monitor = ResourceMonitor(max_ram_gb=100)  # High limit
        assert monitor.check_ram_limit() is False

    def test_check_ram_limit_over_limit(self):
        """Test RAM limit check when over limit."""
        monitor = ResourceMonitor(max_ram_gb=0.1)  # Very low limit
        assert monitor.check_ram_limit() is True

    def test_can_load_model_sufficient_ram(self):
        """Test can_load_model with sufficient RAM."""
        monitor = ResourceMonitor(max_ram_gb=100)  # High limit
        assert monitor.can_load_model("redsage-qwen3-8b-q8_0") is True

    def test_can_load_model_insufficient_ram(self):
        """Test can_load_model with insufficient RAM."""
        monitor = ResourceMonitor(max_ram_gb=5)  # Low limit
        assert monitor.can_load_model("redsage-qwen3-8b-q8_0") is False

    def test_can_load_model_includes_buffer(self):
        """Test that can_load_model includes 2GB safety buffer."""
        monitor = ResourceMonitor(max_ram_gb=20)
        current = monitor.get_current_ram_usage()
        model_size = 8.5
        buffer = 2.0
        
        # Verify buffer is included in calculation
        expected = (current + model_size + buffer) < 20
        actual = monitor.can_load_model("redsage-qwen3-8b-q8_0")
        assert actual == expected

    def test_get_available_ram(self):
        """Test getting available RAM calculation."""
        monitor = ResourceMonitor(max_ram_gb=28)
        available = monitor.get_available_ram()
        assert isinstance(available, float)
        assert available >= 0
        
        # Available should be max - system_usage
        system_usage = monitor.get_system_ram_usage()
        expected_available = max(0, 28 - system_usage)
        assert abs(available - expected_available) < 0.01  # Allow small float difference

    def test_register_and_unregister_model(self):
        """Test registering and unregistering models."""
        monitor = ResourceMonitor()
        
        # Register with explicit memory
        monitor.register_model_loaded("test-model", actual_memory=5.0)
        assert "test-model" in monitor.model_memory_usage
        assert monitor.model_memory_usage["test-model"] == 5.0
        
        # Unregister
        monitor.register_model_unloaded("test-model")
        assert "test-model" not in monitor.model_memory_usage

    def test_register_model_uses_estimation(self):
        """Test that register_model_loaded uses estimation when actual_memory not provided."""
        monitor = ResourceMonitor()
        monitor.register_model_loaded("unknown-model")  # No actual_memory
        
        # Should use default estimation (8.0GB)
        assert monitor.model_memory_usage["unknown-model"] == 8.0

    def test_unregister_nonexistent_model(self):
        """Test unregistering a model that wasn't registered doesn't raise error."""
        monitor = ResourceMonitor()
        # Should not raise error
        monitor.register_model_unloaded("nonexistent-model")

    def test_get_loaded_models_memory(self):
        """Test getting dictionary of loaded models and their memory."""
        monitor = ResourceMonitor()
        monitor.register_model_loaded("model1", 5.0)
        monitor.register_model_loaded("model2", 3.0)
        
        loaded = monitor.get_loaded_models_memory()
        assert loaded == {"model1": 5.0, "model2": 3.0}
        
        # Should return a copy, not the original dict
        loaded["model3"] = 1.0
        assert "model3" not in monitor.model_memory_usage

    def test_get_total_models_memory(self):
        """Test calculating total memory used by all loaded models."""
        monitor = ResourceMonitor()
        monitor.register_model_loaded("model1", 5.0)
        monitor.register_model_loaded("model2", 3.0)
        
        total = monitor.get_total_models_memory()
        assert total == 8.0

    def test_get_total_models_memory_empty(self):
        """Test total memory when no models loaded."""
        monitor = ResourceMonitor()
        assert monitor.get_total_models_memory() == 0.0

    def test_get_memory_stats_structure(self):
        """Test that get_memory_stats returns all required fields."""
        monitor = ResourceMonitor(max_ram_gb=28)
        monitor.register_model_loaded("test-model", 5.0)
        
        stats = monitor.get_memory_stats()
        
        # Verify all required fields exist
        required_fields = [
            "current_process_ram_gb",
            "system_ram_gb",
            "system_ram_percent",
            "available_ram_gb",
            "max_ram_gb",
            "models_memory_gb",
            "exceeds_limit"
        ]
        for field in required_fields:
            assert field in stats
        
        # Verify specific values
        assert stats["max_ram_gb"] == 28
        assert stats["models_memory_gb"] == 5.0
        assert isinstance(stats["exceeds_limit"], bool)

    def test_memory_stats_exceeds_limit_flag(self):
        """Test that exceeds_limit flag is set correctly when limit exceeded."""
        monitor = ResourceMonitor(max_ram_gb=0.1)  # Very low limit
        stats = monitor.get_memory_stats()
        assert stats["exceeds_limit"] is True
        
        # Test with high limit
        monitor_high = ResourceMonitor(max_ram_gb=1000)
        stats_high = monitor_high.get_memory_stats()
        assert stats_high["exceeds_limit"] is False
