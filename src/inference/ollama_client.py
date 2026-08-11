"""
Ollama client for local LLM inference.

This module provides the OllamaClient class for interacting with the Ollama
runtime API. Handles ONLY communication with Ollama - no code generation,
validation, or prompt building.
"""

import asyncio
import logging
from typing import AsyncIterator, Dict, List, Optional, Any
import aiohttp
import json

from .models import ModelInfo, OllamaConfig

logger = logging.getLogger(__name__)


class OllamaClient:
    """
    Client for interacting with Ollama runtime API.
    
    Responsibilities (ONLY):
    - Manage HTTP communication with Ollama API
    - Handle model loading/unloading
    - Stream generation responses
    - Manage connection lifecycle
    
    Does NOT handle:
    - Code generation logic (see CodeGenerator)
    - Prompt building (see PromptBuilder)
    - Code validation (see CodeValidator)
    - Context window management (see ContextWindowManager)
    
    Requirements: 1.1, 1.2, 1.3, 1.4, 1.5
    """
    
    def __init__(self, config: OllamaConfig):
        """
        Initialize Ollama client.
        
        Args:
            config: Ollama configuration
        """
        self.base_url = config.base_url
        self.timeout = config.timeout
        self.available_models = config.available_models
        self.generation_params = config.generation_params
        self.current_model: Optional[str] = None
        self._session: Optional[aiohttp.ClientSession] = None
        
        logger.info(f"OllamaClient initialized with base_url={self.base_url}")
    
    async def __aenter__(self):
        """Async context manager entry."""
        self._session = aiohttp.ClientSession()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self._session:
            await self._session.close()
    
    async def _ensure_session(self):
        """Ensure aiohttp session is initialized."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
    
    async def _api_call(
        self,
        method: str,
        endpoint: str,
        data: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Make API call to Ollama.
        
        Args:
            method: HTTP method (GET, POST, DELETE)
            endpoint: API endpoint
            data: Request payload
            
        Returns:
            Response data as dict
            
        Raises:
            ConnectionError: If Ollama is not available
            TimeoutError: If request times out
        """
        await self._ensure_session()
        url = f"{self.base_url}{endpoint}"
        
        try:
            async with self._session.request(
                method,
                url,
                json=data,
                timeout=aiohttp.ClientTimeout(total=self.timeout)
            ) as response:
                response.raise_for_status()
                return await response.json()
        except aiohttp.ClientError as e:
            logger.error(f"Ollama API call failed: {e}")
            raise ConnectionError(f"Failed to connect to Ollama at {url}: {e}")
        except asyncio.TimeoutError:
            logger.error(f"Ollama API call timed out: {endpoint}")
            raise TimeoutError(f"Ollama request timed out after {self.timeout}s")
    
    async def generate(
        self,
        prompt: str,
        context: Optional[str] = None,
        model: Optional[str] = None,
        stream: bool = True,
        **kwargs
    ) -> AsyncIterator[str]:
        """
        Generate response using specified LLM model.
        
        This is a LOW-LEVEL method that just calls Ollama API.
        For code generation, use CodeGenerator instead.
        
        Args:
            prompt: Prompt to send to model (should be pre-formatted)
            context: Additional context to prepend
            model: Model name to use (if None, uses current model)
            stream: Whether to stream the response
            **kwargs: Additional generation parameters
            
        Yields:
            Generated tokens progressively
            
        Example:
            >>> async for token in client.generate(
            ...     "Explain SQL injection",
            ...     model="redsage-qwen3-8b"
            ... ):
            ...     print(token, end='')
        
        Requirements: 1.1, 1.2, 1.3, 1.4
        """
        await self._ensure_session()
        
        # Use specified model or current model
        target_model = model or self.current_model
        if not target_model:
            raise ValueError("No model specified and no current model loaded")
        
        # Build full prompt with context if provided
        full_prompt = prompt
        if context:
            full_prompt = f"Context:\n{context}\n\nQuery:\n{prompt}"
        
        # Merge generation parameters
        gen_params = {**self.generation_params, **kwargs}
        
        # Prepare request payload
        payload = {
            "model": target_model,
            "prompt": full_prompt,
            "stream": stream,
            "options": gen_params
        }
        
        url = f"{self.base_url}/api/generate"
        
        try:
            async with self._session.post(
                url,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=self.timeout)
            ) as response:
                response.raise_for_status()
                
                if stream:
                    # Stream tokens as they arrive
                    async for line in response.content:
                        if line:
                            try:
                                chunk = json.loads(line)
                                if "response" in chunk:
                                    yield chunk["response"]
                                if chunk.get("done", False):
                                    break
                            except json.JSONDecodeError:
                                continue
                else:
                    # Non-streaming response
                    result = await response.json()
                    yield result.get("response", "")
        
        except aiohttp.ClientError as e:
            logger.error(f"Generation failed: {e}")
            raise ConnectionError(f"Failed to generate response: {e}")
        except asyncio.TimeoutError:
            logger.error("Generation timed out")
            raise TimeoutError(f"Generation timed out after {self.timeout}s")
    
    async def load_model(self, model_name: str) -> bool:
        """
        Load a model in Ollama.
        
        Args:
            model_name: Name of the model to load
            
        Returns:
            True if load successful
            
        Requirements: 1.4, 1.5
        """
        try:
            logger.info(f"Loading model: {model_name}")
            
            # Pull/load model
            response = await self._api_call(
                'POST',
                '/api/pull',
                {'name': model_name}
            )
            
            self.current_model = model_name
            logger.info(f"Model {model_name} loaded successfully")
            return True
        
        except Exception as e:
            logger.error(f"Error loading model {model_name}: {e}")
            return False
    
    async def unload_model(self, model_name: str):
        """
        Unload model from memory.
        
        Args:
            model_name: Name of the model to unload
            
        Requirements: 1.5
        """
        try:
            logger.info(f"Unloading model: {model_name}")
            
            # Note: Ollama doesn't have explicit unload API
            # Models are unloaded automatically when memory is needed
            # We just update our tracking
            if self.current_model == model_name:
                self.current_model = None
            
            logger.info(f"Model {model_name} unloaded")
        
        except Exception as e:
            logger.error(f"Error unloading model {model_name}: {e}")
    
    async def check_model_loaded(self, model_name: str) -> bool:
        """
        Check if a specific model is loaded in memory.
        
        Args:
            model_name: Name of the model to check
            
        Returns:
            True if model is loaded
        """
        try:
            loaded_models = await self.get_loaded_models()
            return model_name in loaded_models
        except Exception:
            return False
    
    async def get_loaded_models(self) -> List[str]:
        """
        Get list of currently loaded models.
        
        Returns:
            List of model names
        """
        try:
            response = await self._api_call('GET', '/api/tags')
            models = response.get('models', [])
            return [model['name'] for model in models]
        except Exception as e:
            logger.error(f"Error getting loaded models: {e}")
            return []
    
    async def get_available_models(self) -> List[ModelInfo]:
        """
        Get information about available models.
        
        Returns:
            List of ModelInfo with name, size, specialization
        """
        # Model information registry
        model_registry = {
            "redsage-qwen3-8b": ModelInfo(
                name="redsage-qwen3-8b",
                size_gb=8.5,
                specialization="Cybersecurity, Python, Bash",
                format="GGUF",
                quantization="Q8_0"
            ),
            "llama-3.1-golang": ModelInfo(
                name="llama-3.1-golang",
                size_gb=8.5,
                specialization="Golang",
                format="GGUF",
                quantization="Q8_0"
            ),
            "llama-3.1-networks": ModelInfo(
                name="llama-3.1-networks",
                size_gb=8.5,
                specialization="Networking",
                format="Safetensors",
                quantization="Q8_0"
            )
        }
        
        return [
            model_registry.get(name, ModelInfo(
                name=name,
                size_gb=8.0,
                specialization="General",
                format="GGUF",
                quantization="Q8_0"
            ))
            for name in self.available_models
        ]
    
    async def check_connection(self) -> bool:
        """
        Check if Ollama is available and responding.
        
        Returns:
            True if Ollama is available
        """
        try:
            await self._api_call('GET', '/api/tags')
            return True
        except Exception as e:
            logger.error(f"Ollama connection check failed: {e}")
            return False
