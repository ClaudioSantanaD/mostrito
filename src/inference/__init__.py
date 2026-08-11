"""
Inference module for local LLM execution via Ollama.

This module provides components for:
- Ollama API communication (OllamaClient)
- Code generation with validation (CodeGenerator)
- Prompt building (PromptBuilder)
- Code validation (CodeValidator)
- Context window management (ContextWindowManager)
"""

from .ollama_client import OllamaClient
from .code_generator import CodeGenerator
from .prompt_builder import PromptBuilder
from .code_validator import CodeValidator
from .context_manager import ContextWindowManager
from .models import (
    OllamaConfig,
    ModelInfo,
    MemoryStats,
    CodeGenerationResult,
    ValidationResult,
    PromptTemplate
)

__all__ = [
    # Main classes
    'OllamaClient',
    'CodeGenerator',
    'PromptBuilder',
    'CodeValidator',
    'ContextWindowManager',
    
    # Data models
    'OllamaConfig',
    'ModelInfo',
    'MemoryStats',
    'CodeGenerationResult',
    'ValidationResult',
    'PromptTemplate',
]
