"""
Data models for inference module.

This module contains all dataclasses used across the inference components.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class ModelInfo:
    """Information about an LLM model."""
    name: str
    size_gb: float
    specialization: str
    format: str  # 'GGUF', 'Safetensors'
    quantization: str  # 'Q8_0', 'Q5_K_M', etc.


@dataclass
class MemoryStats:
    """Memory usage statistics."""
    total_ram_gb: float
    used_ram_gb: float
    available_ram_gb: float
    model_ram_gb: float


@dataclass
class CodeGenerationResult:
    """Result of code generation with validation."""
    code: str
    language: str
    syntax_valid: bool
    syntax_errors: List[str]
    has_comments: bool
    generation_time_ms: float
    model_used: str
    warnings: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationResult:
    """Result of code syntax validation."""
    valid: bool
    errors: List[str]
    warnings: List[str] = field(default_factory=list)
    line_numbers: List[int] = field(default_factory=list)


@dataclass
class OllamaConfig:
    """Configuration for Ollama client."""
    base_url: str = "http://localhost:11434"
    timeout: int = 300
    available_models: List[str] = field(default_factory=list)
    generation_params: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if not self.available_models:
            self.available_models = [
                "redsage-qwen3-8b",
                "llama-3.1-golang",
                "llama-3.1-networks"
            ]
        if not self.generation_params:
            self.generation_params = {
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "num_predict": 2048
            }


@dataclass
class PromptTemplate:
    """Template for prompt construction."""
    template: str
    required_vars: List[str]
    optional_vars: List[str] = field(default_factory=list)
    domain: str = "general"
    language: str = "python"
