"""Pydantic models for configuration validation."""

from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

# --- 1. MODELOS DE DOMINIO ---

class DomainModelConfig(BaseModel):
  """Configuration for a domain-specific LLM model."""
  primary: str = Field(..., description="Primary model name")
  backup: Optional[str] = Field(None, description="Backup model name")
  specialization: str = Field(..., description="Model specialization description")

class EmbeddingsConfig(BaseModel):
  """Configuration for embedding models."""
  model: str = Field(..., description="Embedding model name")
  dimension: int = Field(..., ge=1, description="Embedding dimension")

class VulnerabilityDetectionConfig(BaseModel):
  """Configuration for vulnerability detection."""
    model: str = Field(..., description="Vulnerability detection model name")
  threshold: float = Field(..., ge=0.0, le=1.0, description="Detection threshold")
  enabled: bool = Field(True, description="Whether vulnerability detection is enabled")

class LLMModelsConfig(BaseModel):
  """Configuration for LLM models by domain."""
  cybersecurity: DomainModelConfig
  golang: DomainModelConfig
  networking: DomainModelConfig
  python: DomainModelConfig
  bash: DomainModelConfig

class ModelsConfig(BaseModel):
  """Configuration for all models."""
  llm: LLMModelsConfig
  embeddings: Dict[str, EmbeddingsConfig]
  vulnerability_detection: VulnerabilityDetectionConfig

# --- 2. ENRUTAMIENTO Y GESTIÓN ---

class DomainRouterConfig(BaseModel):
  """Configuration for domain-aware model router."""
  confidence_threshold: float = Field(..., ge=0.0, le=1.0, description="Minimum confidence for domain detection")
  multi_domain_strategy: str = Field(..., description="Strategy for multi-domain queries: 'decompose' or 'primary_domain'")
  domain_keywords: Dict[str, List[str]] = Field(..., description="Keywords for each domain")

  @field_validator("multi_domain_strategy")
  @classmethod
  def validate_strategy(cls, v: str) -> str:
    if v not in ["decompose", "primary_domain"]:
      raise ValueError("multi_domain_strategy must be 'decompose' or 'primary_domain'")
    return v

class ModelManagementConfig(BaseModel):
  """Configuration for model management."""
  model_idle_timeout_minutes: int = Field(..., ge=1, description="Idle timeout before unloading model")
  enable_dynamic_loading: bool = Field(True, description="Whether to enable dynamic model loading")
  preload_model: Optional[str] = Field(None, description="Model to preload on startup")
  unload_strategy: str = Field(..., description="Strategy for unloading models: 'lru'")

  @field_validator("unload_strategy")
  @classmethod
  def validate_unload_strategy(cls, v: str) -> str:
    if v != "lru":
      raise ValueError("unload_strategy must be 'lru'")
    return v

class GenerationConfig(BaseModel):
  """Configuration for text generation."""
  temperature: float = Field(..., ge=0.0, le=2.0, description="Generation temperature")
  top_p: float = Field(..., ge=0.0, le=1.0, description="Top-p sampling parameter")
  max_tokens: int = Field(..., ge=1, description="Maximum tokens to generate")
  num_ctx: int = Field(..., ge=1, description="Context window size")

class OllamaConfig(BaseModel):
  """Configuration for Ollama client."""
  base_url: str = Field(..., description="Ollama API base URL")
  generation: GenerationConfig
  timeout_seconds: int = Field(..., ge=1, description="Request timeout in seconds")

# --- 3. RAG Y DATOS ---

class CollectionConfig(BaseModel):
  """Configuration for a vector database collection."""
  embedding_model: str = Field(..., description="Embedding model for this collection")
  description: str = Field(..., description="Collection description")

class VectorDBConfig(BaseModel):
  """Configuration for vector database."""
  backend: str = Field(..., description="Vector DB backend: 'chromadb' or 'qdrant'")
  path: Path = Field(..., description="Path to vector database storage")
  collections: Dict[str, CollectionConfig]

  @field_validator("backend")
  @classmethod
  def validate_backend(cls, v: str) -> str:
    if v not in ["chromadb", "qdrant"]:
      raise ValueError("backend must be 'chromadb' or 'qdrant'")
    return v

class RAGConfig(BaseModel):
  """Configuration for RAG module."""
  chunk_size: int = Field(..., ge=1, description="Document chunk size in tokens")
  chunk_overlap: int = Field(..., ge=0, description="Overlap between chunks")
  top_k: int = Field(..., ge=1, description="Number of chunks to retrieve")
  min_similarity: float = Field(..., ge=0.0, le=1.0, description="Minimum similarity threshold")
  use_reranking: bool = Field(False, description="Whether to use reranking")
  document_dirs: Dict[str, Path] = Field(..., description="Document directories by domain")

class DatasetItemConfig(BaseModel):
  """Configuration for a single HuggingFace dataset."""
  name: str = Field(..., description="Dataset name on HuggingFace")
  max_samples: Optional[int] = Field(None, description="Maximum samples to load")
  sampling_strategy: str = Field("random", description="Sampling strategy")
  priority: int = Field(1, ge=1, le=3, description="Dataset priority (1=highest)")

  @field_validator("sampling_strategy")
  @classmethod
  def validate_sampling_strategy(cls, v: str) -> str:
    if v not in ["random", "sequential", "stratified"]:
      raise ValueError("sampling_strategy must be 'random', 'sequential', or 'stratified'")
    return v

class ProcessingConfig(BaseModel):
  """Configuration for dataset processing."""
  min_length: int = Field(..., ge=1, description="Minimum content length")
  max_length: int = Field(..., ge=1, description="Maximum content length")
  remove_duplicates: bool = Field(True, description="Whether to remove duplicates")
  chunk_size: int = Field(..., ge=1, description="Chunk size for processing")
  chunk_overlap: int = Field(..., ge=0, description="Chunk overlap")
  batch_size: int = Field(..., ge=1, description="Batch size for embedding generation")

class DatasetsConfig(BaseModel):
  """Configuration for HuggingFace datasets."""
  cache_dir: Path = Field(..., description="Cache directory for datasets")
  processed_dir: Path = Field(..., description="Directory for processed datasets")
  processing: ProcessingConfig
  cybersecurity: List[DatasetItemConfig] = Field(default_factory=list)
  golang: List[DatasetItemConfig] = Field(default_factory=list)
  python: List[DatasetItemConfig] = Field(default_factory=list)
  bash: List[DatasetItemConfig] = Field(default_factory=list)
  networking: List[DatasetItemConfig] = Field(default_factory=list)

# --- 4. SISTEMA, MEMORIA Y LOGS ---

class HRMConfig(BaseModel):
  """Configuration for HRM agent."""
  max_subtasks: int = Field(..., ge=1, description="Maximum number of subtasks")
  max_iterations: int = Field(..., ge=1, description="Maximum iterations")
  planning_temperature: float = Field(..., ge=0.0, le=2.0, description="Temperature for planning")
  execution_temperature: float = Field(..., ge=0.0, le=2.0, description="Temperature for execution")
  enable_domain_routing: bool = Field(True, description="Whether to enable domain routing")

class MemoryConfig(BaseModel):
  """Configuration for memory system."""
  short_term_db: Path = Field(..., description="Path to short-term memory database")
  long_term_db: Path = Field(..., description="Path to long-term memory database")
  max_history_messages: int = Field(..., ge=1, description="Maximum history messages")
  cleanup_days: int = Field(..., ge=1, description="Days before cleanup")
  enable_success_scoring: bool = Field(True, description="Whether to enable success scoring")
  feedback_keywords: Dict[str, List[str]] = Field(default_factory=dict, description="Feedback keywords")

class ResourcesConfig(BaseModel):
  """Configuration for resource monitoring."""
  # Fuente única para la RAM
  max_ram_gb: int = Field(..., ge=1, description="Maximum RAM in GB for the entire system")
  enable_memory_monitoring: bool = Field(True, description="Whether to enable memory monitoring")
  memory_check_interval_seconds: int = Field(..., ge=1, description="Memory check interval")
  auto_cleanup_on_high_memory: bool = Field(True, description="Whether to auto-cleanup on high memory")
  ram_warning_threshold_gb: int = Field(..., ge=1, description="RAM warning threshold")

class CLIConfig(BaseModel):
  """Configuration for CLI interface."""
  theme: str = Field(..., description="CLI theme")
  show_progress: bool = Field(True, description="Whether to show progress")
  stream_responses: bool = Field(True, description="Whether to stream responses")
  show_model_info: bool = Field(True, description="Whether to show model info")
  show_security_warnings: bool = Field(True, description="Whether to show security warnings")
  save_long_responses: bool = Field(True, description="Whether to save long responses")
  response_file_prefix: str = Field(..., description="Prefix for response files")
  max_display_length: int = Field(..., ge=1, description="Maximum display length")

class LoggingConfig(BaseModel):
  """Configuration for logging."""
  level: str = Field(..., description="Logging level")
  file: Path = Field(..., description="Log file path")
  max_file_size_mb: int = Field(..., ge=1, description="Maximum log file size in MB")
  backup_count: int = Field(..., ge=0, description="Number of backup log files")
  format: str = Field(..., description="Log format string")

  @field_validator("level")
  @classmethod
  def validate_level(cls, v: str) -> str:
    valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    if v.upper() not in valid_levels:
      raise ValueError(f"level must be one of {valid_levels}")
    return v.upper()

class SystemConfig(BaseModel):
  """Complete system configuration."""
  models: ModelsConfig
  domain_router: DomainRouterConfig
  model_management: ModelManagementConfig
  ollama: OllamaConfig
    vector_db: VectorDBConfig
    rag: RAGConfig
    datasets: DatasetsConfig
    hrm: HRMConfig
    memory: MemoryConfig
    resources: ResourcesConfig
    cli: CLIConfig
    logging: LoggingConfig