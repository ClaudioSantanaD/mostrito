"""Tests for configuration system."""

from pathlib import Path

import pytest

from src.config import ConfigManager, SystemConfig
from src.config.manager import ConfigurationError


def test_load_default_config():
    """Test loading the default configuration file."""
    config_path = Path("config/config.yaml")
    
    if not config_path.exists():
        pytest.skip("Default config file not found")
    
    config = ConfigManager.load_config(config_path)
    
    assert isinstance(config, SystemConfig)
    assert config.models.llm.cybersecurity.primary == "redsage-qwen3-8b-q8_0"
    assert config.ollama.base_url == "http://localhost:11434"
    assert config.vector_db.backend in ["chromadb", "qdrant"]


def test_config_validation():
    """Test configuration validation."""
    config_path = Path("config/config.yaml")
    
    if not config_path.exists():
        pytest.skip("Default config file not found")
    
    config = ConfigManager.load_config(config_path)
    warnings = ConfigManager.validate_config(config)
    
    # Warnings are acceptable (e.g., directories don't exist yet)
    assert isinstance(warnings, list)


def test_invalid_config_file():
    """Test error handling for non-existent config file."""
    with pytest.raises(ConfigurationError) as exc_info:
        ConfigManager.load_config(Path("nonexistent.yaml"))
    
    assert "not found" in str(exc_info.value).lower()


def test_config_temperature_validation():
    """Test that temperature validation works."""
    config_dict = {
        "models": {
            "llm": {
                "cybersecurity": {
                    "primary": "test-model",
                    "specialization": "test"
                },
                "golang": {
                    "primary": "test-model",
                    "specialization": "test"
                },
                "networking": {
                    "primary": "test-model",
                    "specialization": "test"
                },
                "python": {
                    "primary": "test-model",
                    "specialization": "test"
                },
                "bash": {
                    "primary": "test-model",
                    "specialization": "test"
                }
            },
            "embeddings": {
                "general": {
                    "model": "test-embed",
                    "dimension": 768,
                    "use_reranking": False
                }
            },
            "vulnerability_detection": {
                "model": "test-vuln",
                "threshold": 0.7,
                "enabled": True
            }
        },
        "domain_router": {
            "confidence_threshold": 0.6,
            "multi_domain_strategy": "decompose",
            "domain_keywords": {
                "cybersecurity": ["security"],
                "golang": ["go"],
                "networking": ["network"],
                "python": ["python"],
                "bash": ["bash"]
            }
        },
        "model_management": {
            "max_ram_gb": 28,
            "model_idle_timeout_minutes": 5,
            "enable_dynamic_loading": True,
            "unload_strategy": "lru"
        },
        "ollama": {
            "base_url": "http://localhost:11434",
            "generation": {
                "temperature": 3.0,  # Invalid: > 2.0
                "top_p": 0.9,
                "max_tokens": 4096,
                "num_ctx": 8192
            },
            "timeout_seconds": 300
        },
        "vector_db": {
            "backend": "chromadb",
            "path": "./data/vectordb",
            "collections": {}
        },
        "rag": {
            "chunk_size": 512,
            "chunk_overlap": 50,
            "top_k": 5,
            "min_similarity": 0.7,
            "use_reranking": False,
            "document_dirs": {}
        },
        "datasets": {
            "cache_dir": "./data/cache",
            "processed_dir": "./data/processed",
            "processing": {
                "min_length": 50,
                "max_length": 8192,
                "remove_duplicates": True,
                "chunk_size": 512,
                "chunk_overlap": 50,
                "batch_size": 32
            }
        },
        "hrm": {
            "max_subtasks": 5,
            "max_iterations": 3,
            "planning_temperature": 0.3,
            "execution_temperature": 0.7,
            "enable_domain_routing": True
        },
        "memory": {
            "short_term_db": "./data/memory/short_term.db",
            "long_term_db": "./data/memory/long_term.db",
            "max_history_messages": 50,
            "cleanup_days": 30,
            "enable_success_scoring": True
        },
        "resources": {
            "max_ram_gb": 28,
            "enable_memory_monitoring": True,
            "memory_check_interval_seconds": 30,
            "auto_cleanup_on_high_memory": True,
            "ram_warning_threshold_gb": 26
        },
        "cli": {
            "theme": "monokai",
            "show_progress": True,
            "stream_responses": True,
            "show_model_info": True,
            "show_security_warnings": True,
            "save_long_responses": True,
            "response_file_prefix": "respuesta",
            "max_display_length": 10000
        },
        "logging": {
            "level": "INFO",
            "file": "./logs/chatbot.log",
            "max_file_size_mb": 10,
            "backup_count": 5,
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        }
    }
    
    with pytest.raises(ConfigurationError) as exc_info:
        ConfigManager.from_dict(config_dict)
    
    assert "temperature" in str(exc_info.value).lower()


def test_config_backend_validation():
    """Test that vector DB backend validation works."""
    config_path = Path("config/config.yaml")
    
    if not config_path.exists():
        pytest.skip("Default config file not found")
    
    config = ConfigManager.load_config(config_path)
    
    # Should be valid
    assert config.vector_db.backend in ["chromadb", "qdrant"]
