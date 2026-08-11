"""Configuration manager for loading and validating configuration."""

import json
from pathlib import Path
from typing import Any, Dict, List

import yaml
from pydantic import ValidationError

from .models import SystemConfig


class ConfigurationError(Exception):
    """Exception raised for configuration errors."""
    pass


class ConfigManager:
    """Manager for loading and validating system configuration."""

    @staticmethod
    def load_config(config_path: Path) -> SystemConfig:
        """
        Load and validate configuration from YAML or JSON file.

        Args:
            config_path: Path to configuration file

        Returns:
            Validated SystemConfig instance

        Raises:
            ConfigurationError: If configuration is invalid or file cannot be read
        """
        if not config_path.exists():
            raise ConfigurationError(f"Configuration file not found: {config_path}")

        try:
            # OPTIMIZACIÓN: Abrimos el archivo una sola vez
            with open(config_path, "r", encoding="utf-8") as f:
                if config_path.suffix in [".yaml", ".yml"]:
                    config_dict = yaml.safe_load(f)
                elif config_path.suffix == ".json":
                    config_dict = json.load(f)
                else:
                    raise ConfigurationError(
                        f"Unsupported configuration file format: {config_path.suffix}. "
                        "Use .yaml, .yml, or .json"
                    )

            # Validate and create config
            return ConfigManager.from_dict(config_dict)

        except yaml.YAMLError as e:
            raise ConfigurationError(f"Error parsing YAML configuration: {e}")
        except json.JSONDecodeError as e:
            raise ConfigurationError(f"Error parsing JSON configuration: {e}")
        except IOError as e:
            raise ConfigurationError(f"Error reading configuration file: {e}")

    @staticmethod
    def from_dict(config_dict: Dict[str, Any]) -> SystemConfig:
        """
        Create SystemConfig from dictionary with validation.

        Args:
            config_dict: Configuration dictionary

        Returns:
            Validated SystemConfig instance

        Raises:
            ConfigurationError: If configuration is invalid
        """
        try:
            return SystemConfig(**config_dict)
        except ValidationError as e:
            # Format validation errors into a readable message
            error_messages = []
            for error in e.errors():
                field = " -> ".join(str(loc) for loc in error["loc"])
                message = error["msg"]
                error_messages.append(f"  - {field}: {message}")

            raise ConfigurationError(
                "Configuration validation failed:\n" + "\n".join(error_messages)
            )

    @staticmethod
    def validate_config(config: SystemConfig) -> List[str]:
        """
        Validate configuration and return list of warnings (non-fatal issues).

        Args:
            config: SystemConfig to validate

        Returns:
            List of warning messages
        """
        warnings = []

        # Check if document directories exist
        for domain, doc_dir in config.rag.document_dirs.items():
            if not doc_dir.exists():
                warnings.append(
                    f"Document directory for {domain} does not exist: {doc_dir}"
                )

        # Check if database paths are writable
        for db_name, db_path in [
            ("short_term", config.memory.short_term_db),
            ("long_term", config.memory.long_term_db),
        ]:
            db_dir = db_path.parent
            if not db_dir.exists():
                warnings.append(
                    f"Database directory for {db_name} memory does not exist: {db_dir}"
                )

        # Check vector DB path
        if not config.vector_db.path.parent.exists():
            warnings.append(
                f"Vector database directory does not exist: {config.vector_db.path.parent}"
            )

        # Check dataset directories
        if not config.datasets.cache_dir.exists():
            warnings.append(
                f"Dataset cache directory does not exist: {config.datasets.cache_dir}"
            )
        if not config.datasets.processed_dir.exists():
            warnings.append(
                f"Dataset processed directory does not exist: {config.datasets.processed_dir}"
            )

        # Check log directory
        log_dir = config.logging.file.parent
        if not log_dir.exists():
            warnings.append(f"Log directory does not exist: {log_dir}")

        # CORRECCIÓN: Eliminamos la validación cruzada de RAM porque centralizamos la RAM en config.resources
        
        # Check RAM warning threshold
        if config.resources.ram_warning_threshold_gb >= config.resources.max_ram_gb:
            warnings.append(
                f"RAM warning threshold ({config.resources.ram_warning_threshold_gb}GB) "
                f"should be less than max RAM ({config.resources.max_ram_gb}GB)"
            )

        return warnings

    @staticmethod
    def get_default_config() -> SystemConfig:
        """
        Get default configuration.

        Returns:
            SystemConfig with default values
        """
        # Load from default config file
        default_config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        if default_config_path.exists():
            return ConfigManager.load_config(default_config_path)

        # If default config doesn't exist, raise error
        raise ConfigurationError(
            f"Default configuration file not found: {default_config_path}"
        )

    @staticmethod
    def save_config(config: SystemConfig, output_path: Path) -> None:
        """
        Save configuration to YAML file.

        Args:
            config: SystemConfig to save
            output_path: Path to output file
        """
        config_dict = config.model_dump(mode="python")

        # Convert Path objects to strings for YAML serialization
        def convert_paths(obj: Any) -> Any:
            if isinstance(obj, Path):
                return str(obj)
            elif isinstance(obj, dict):
                return {k: convert_paths(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_paths(item) for item in obj]
            return obj

        config_dict = convert_paths(config_dict)

        with open(output_path, "w", encoding="utf-8") as f:
            yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)