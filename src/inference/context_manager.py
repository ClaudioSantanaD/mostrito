"""
Context window manager for LLM inference.

Manages context window size, truncation, and token estimation.
"""

import logging
from typing import Any, List, Optional

logger = logging.getLogger(__name__)


class ContextWindowManager:
    """
    Manages the context window of the model.
    
    Responsibilities:
    - Monitor prompt + context size
    - Truncate RAG context if exceeds limits
    - Prioritize most relevant chunks
    - Keep main prompt intact
    
    Requirements: 1.3, 1.4
    """
    
    def __init__(self, max_tokens: int = 8192):
        """
        Initialize context window manager.
        
        Args:
            max_tokens: Maximum tokens allowed in context window
        """
        self.max_tokens = max_tokens
    
    def fit_context(
        self,
        prompt: str,
        rag_chunks: List[Any],
        max_rag_tokens: Optional[int] = None
    ) -> tuple[str, List[Any]]:
        """
        Adjust context to fit within context window.
        
        Args:
            prompt: Main prompt (always preserved)
            rag_chunks: List of RAG document chunks
            max_rag_tokens: Maximum tokens for RAG context
            
        Returns:
            Tuple of (prompt, filtered_chunks)
            
        Strategy:
        - Estimate token count (rough: 1 token ≈ 4 chars)
        - Reserve space for prompt
        - Fit as many high-relevance chunks as possible
        - Truncate from lowest relevance first
        """
        if max_rag_tokens is None:
            max_rag_tokens = self.max_tokens // 2  # Reserve 50% for RAG
        
        # Estimate prompt tokens
        prompt_tokens = self.estimate_tokens(prompt)
        
        # Calculate available tokens for RAG (ensure minimum space)
        available_rag_tokens = max(
            0,
            min(
                max_rag_tokens,
                self.max_tokens - prompt_tokens - 100  # Reserve 100 for safety
            )
        )
        
        if available_rag_tokens <= 0:
            logger.warning("Prompt too long, no space for RAG context")
            return prompt, []
        
        # Fit chunks within available tokens
        fitted_chunks = []
        used_tokens = 0
        
        # Sort chunks by relevance (assuming they have a score attribute)
        sorted_chunks = sorted(
            rag_chunks,
            key=lambda c: c.get('score', 0.0) if isinstance(c, dict) else getattr(c, 'score', 0.0),
            reverse=True
        )
        
        for chunk in sorted_chunks:
            chunk_text = getattr(chunk, 'content', str(chunk))
            chunk_tokens = self.estimate_tokens(chunk_text)
            
            if used_tokens + chunk_tokens <= available_rag_tokens:
                fitted_chunks.append(chunk)
                used_tokens += chunk_tokens
            else:
                # No more space
                break
        
        if len(fitted_chunks) < len(rag_chunks):
            logger.info(
                f"Context truncated: {len(fitted_chunks)}/{len(rag_chunks)} chunks fit "
                f"({used_tokens}/{available_rag_tokens} tokens)"
            )
        
        return prompt, fitted_chunks
    
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate token count for text.
        
        Rough estimation: 1 token ≈ 4 characters
        More accurate would require tokenizer, but this is sufficient
        for context window management.
        
        Args:
            text: Text to estimate tokens for
            
        Returns:
            Estimated token count
        """
        return len(text) // 4
    
    def get_max_tokens(self) -> int:
        """Get maximum tokens allowed."""
        return self.max_tokens
    
    def set_max_tokens(self, max_tokens: int):
        """Set maximum tokens allowed."""
        self.max_tokens = max_tokens
        logger.info(f"Context window updated to {max_tokens} tokens")
    
    def can_fit(self, text: str) -> bool:
        """
        Check if text can fit in context window.
        
        Args:
            text: Text to check
            
        Returns:
            True if text fits within max_tokens
        """
        return self.estimate_tokens(text) <= self.max_tokens
    
    def truncate_text(self, text: str, max_tokens: Optional[int] = None) -> str:
        """
        Truncate text to fit within token limit.
        
        Args:
            text: Text to truncate
            max_tokens: Maximum tokens (uses self.max_tokens if None)
            
        Returns:
            Truncated text
        """
        target_tokens = max_tokens or self.max_tokens
        estimated_tokens = self.estimate_tokens(text)
        
        if estimated_tokens <= target_tokens:
            return text
        
        # Calculate approximate character limit
        char_limit = target_tokens * 4
        truncated = text[:char_limit]
        
        logger.warning(
            f"Text truncated from {estimated_tokens} to ~{target_tokens} tokens"
        )
        
        return truncated
