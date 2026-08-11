"""Domain-aware model routing for multi-model architecture."""

from .domain_router import (
    DomainAwareModelRouter,
    DomainDetection,
    ModelSelection,
)

__all__ = [
    "DomainAwareModelRouter",
    "DomainDetection",
    "ModelSelection",
]
