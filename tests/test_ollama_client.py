"""
Unit tests for OllamaClient.

Tests the Ollama client functionality including connection management,
model loading/unloading, generation, and context window management.
"""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from src.inference.ollama_client import (
    OllamaClient,
    OllamaConfig,
    ContextWindowManager,
    ModelInfo,
    CodeGenerationResult
)


@pytest.fixture
def ollama_config():
    """Create test Ollama configuration."""
    return OllamaConfig(
        base_url="http://localhost:11434",
        timeout=60,
        available_models=["test-model"],
        generation_params={
            "temperature": 0.7,
            "top_p": 0.9
        }
    )


@pytest.fixture
def ollama_client(ollama_config):
    """Create OllamaClient instance for testing."""
    return OllamaClient(ollama_config)


class TestOllamaClient:
    """Test suite for OllamaClient."""
    
    def test_initialization(self, ollama_client, ollama_config):
        """Test OllamaClient initialization."""
        assert ollama_client.base_url == ollama_config.base_url
        assert ollama_client.timeout == ollama_config.timeout
        assert ollama_client.available_models == ollama_config.available_models
        assert ollama_client.current_model is None
    
    @pytest.mark.asyncio
    async def test_context_manager(self, ollama_client):
        """Test async context manager protocol."""
        async with ollama_client as client:
            assert client._session is not None
            assert not client._session.closed
        
        # Session should be closed after exit
        assert ollama_client._session.closed
    
    @pytest.mark.asyncio
    async def test_check_connection_success(self, ollama_client):
        """Test successful connection check."""
        with patch.object(ollama_client, '_api_call', new_callable=AsyncMock) as mock_api:
            mock_api.return_value = {'models': []}
            
            result = await ollama_client.check_connection()
            
            assert result is True
            mock_api.assert_called_once_with('GET', '/api/tags')
    
    @pytest.mark.asyncio
    async def test_check_connection_failure(self, ollama_client):
        """Test connection check failure."""
        with patch.object(ollama_client, '_api_call', new_callable=AsyncMock) as mock_api:
            mock_api.side_effect = ConnectionError("Connection failed")
            
            result = await ollama_client.check_connection()
            
            assert result is False
    
    @pytest.mark.asyncio
    async def test_load_model_success(self, ollama_client):
        """Test successful model loading."""
        with patch.object(ollama_client, '_api_call', new_callable=AsyncMock) as mock_api:
            mock_api.return_value = {'status': 'success'}
            
            result = await ollama_client.load_model("test-model")
            
            assert result is True
            assert ollama_client.current_model == "test-model"
            mock_api.assert_called_once_with(
                'POST',
                '/api/pull',
                {'name': 'test-model'}
            )
    
    @pytest.mark.asyncio
    async def test_load_model_failure(self, ollama_client):
        """Test model loading failure."""
        with patch.object(ollama_client, '_api_call', new_callable=AsyncMock) as mock_api:
            mock_api.side_effect = Exception("Load failed")
            
            result = await ollama_client.load_model("test-model")
            
            assert result is False
            assert ollama_client.current_model is None
    
    @pytest.mark.asyncio
    async def test_unload_model(self, ollama_client):
        """Test model unloading."""
        ollama_client.current_model = "test-model"
        
        await ollama_client.unload_model("test-model")
        
        assert ollama_client.current_model is None
    
    @pytest.mark.asyncio
    async def test_get_loaded_models(self, ollama_client):
        """Test getting list of loaded models."""
        with patch.object(ollama_client, '_api_call', new_callable=AsyncMock) as mock_api:
            mock_api.return_value = {
                'models': [
                    {'name': 'model1'},
                    {'name': 'model2'}
                ]
            }
            
            models = await ollama_client.get_loaded_models()
            
            assert models == ['model1', 'model2']
            mock_api.assert_called_once_with('GET', '/api/tags')
    
    @pytest.mark.asyncio
    async def test_check_model_loaded(self, ollama_client):
        """Test checking if specific model is loaded."""
        with patch.object(ollama_client, 'get_loaded_models', new_callable=AsyncMock) as mock_get:
            mock_get.return_value = ['model1', 'model2']
            
            assert await ollama_client.check_model_loaded('model1') is True
            assert await ollama_client.check_model_loaded('model3') is False
    
    @pytest.mark.asyncio
    async def test_get_available_models(self, ollama_client):
        """Test getting available models information."""
        ollama_client.available_models = ["redsage-qwen3-8b", "llama-3.1-golang"]
        
        models = await ollama_client.get_available_models()
        
        assert len(models) == 2
        assert all(isinstance(m, ModelInfo) for m in models)
        assert models[0].name == "redsage-qwen3-8b"
        assert models[0].specialization == "Cybersecurity, Python, Bash"
    
    def test_build_code_prompt_python(self, ollama_client):
        """Test building Python code generation prompt."""
        prompt = ollama_client._build_code_prompt("Create a function", "python")
        
        assert "Python" in prompt
        assert "PEP 8" in prompt
        assert "Create a function" in prompt
    
    def test_build_code_prompt_golang(self, ollama_client):
        """Test building Golang code generation prompt."""
        prompt = ollama_client._build_code_prompt("Create a function", "golang")
        
        assert "Go" in prompt
        assert "idiomatic" in prompt
        assert "Create a function" in prompt
    
    def test_build_code_prompt_bash(self, ollama_client):
        """Test building Bash code generation prompt."""
        prompt = ollama_client._build_code_prompt("Create a script", "bash")
        
        assert "Bash" in prompt
        assert "set -e" in prompt
        assert "Create a script" in prompt
    
    def test_extract_code_from_markdown(self, ollama_client):
        """Test extracting code from markdown blocks."""
        text = """Here is the code:
```python
def hello():
    print("Hello")
```
That's it!"""
        
        code = ollama_client._extract_code_from_markdown(text)
        
        assert code == 'def hello():\n    print("Hello")'
    
    def test_extract_code_no_markdown(self, ollama_client):
        """Test extracting code when no markdown blocks present."""
        text = "def hello():\n    print('Hello')"
        
        code = ollama_client._extract_code_from_markdown(text)
        
        assert code == text
    
    def test_validate_syntax_python_valid(self, ollama_client):
        """Test Python syntax validation with valid code."""
        code = "def hello():\n    print('Hello')"
        
        assert ollama_client._validate_syntax(code, "python") is True
    
    def test_validate_syntax_python_invalid(self, ollama_client):
        """Test Python syntax validation with unbalanced brackets."""
        code = "def hello():\n    print('Hello'"
        
        assert ollama_client._validate_syntax(code, "python") is False
    
    def test_validate_syntax_golang_valid(self, ollama_client):
        """Test Golang syntax validation with valid code."""
        code = "func main() {\n    fmt.Println(\"Hello\")\n}"
        
        assert ollama_client._validate_syntax(code, "golang") is True
    
    def test_validate_syntax_golang_invalid(self, ollama_client):
        """Test Golang syntax validation with unbalanced braces."""
        code = "func main() {\n    fmt.Println(\"Hello\")"
        
        assert ollama_client._validate_syntax(code, "golang") is False
    
    def test_has_comments_python(self, ollama_client):
        """Test comment detection in Python code."""
        code_with_comments = "# This is a comment\ndef hello():\n    pass"
        code_without_comments = "def hello():\n    pass"
        
        assert ollama_client._has_comments(code_with_comments, "python") is True
        assert ollama_client._has_comments(code_without_comments, "python") is False
    
    def test_has_comments_golang(self, ollama_client):
        """Test comment detection in Golang code."""
        code_with_comments = "// This is a comment\nfunc main() {}"
        code_without_comments = "func main() {}"
        
        assert ollama_client._has_comments(code_with_comments, "golang") is True
        assert ollama_client._has_comments(code_without_comments, "golang") is False
    
    def test_has_comments_bash(self, ollama_client):
        """Test comment detection in Bash code."""
        code_with_comments = "#!/bin/bash\n# This is a comment\necho 'Hello'"
        code_without_comments = "#!/bin/bash\necho 'Hello'"
        
        assert ollama_client._has_comments(code_with_comments, "bash") is True
        assert ollama_client._has_comments(code_without_comments, "bash") is False


class TestContextWindowManager:
    """Test suite for ContextWindowManager."""
    
    def test_initialization(self):
        """Test ContextWindowManager initialization."""
        manager = ContextWindowManager(max_tokens=4096)
        
        assert manager.max_tokens == 4096
    
    def test_estimate_tokens(self):
        """Test token estimation."""
        manager = ContextWindowManager()
        
        # Rough estimate: 1 token ≈ 4 chars
        text = "a" * 400  # 400 chars
        tokens = manager._estimate_tokens(text)
        
        assert tokens == 100  # 400 / 4
    
    def test_fit_context_all_chunks_fit(self):
        """Test fitting context when all chunks fit."""
        manager = ContextWindowManager(max_tokens=1000)
        
        prompt = "Test prompt"
        chunks = [
            type('Chunk', (), {'content': 'chunk1', 'score': 0.9})(),
            type('Chunk', (), {'content': 'chunk2', 'score': 0.8})(),
        ]
        
        fitted_prompt, fitted_chunks = manager.fit_context(prompt, chunks)
        
        assert fitted_prompt == prompt
        assert len(fitted_chunks) == 2
    
    def test_fit_context_truncation_needed(self):
        """Test fitting context when truncation is needed."""
        manager = ContextWindowManager(max_tokens=400)
        
        prompt = "Test prompt"  # Small prompt (~3 tokens)
        # Create chunks where some fit but not all
        # max_tokens = 400
        # max_rag_tokens = 400 // 2 = 200
        # available = min(200, 400 - 3 - 100) = min(200, 297) = 200 tokens
        # Chunk sizes: 300 chars = 75 tokens each
        # So 2 chunks fit (150 tokens), but not all 3
        chunks = [
            type('Chunk', (), {'content': 'a' * 300, 'score': 0.9})(),
            type('Chunk', (), {'content': 'b' * 300, 'score': 0.8})(),
            type('Chunk', (), {'content': 'c' * 300, 'score': 0.7})(),
        ]
        
        fitted_prompt, fitted_chunks = manager.fit_context(prompt, chunks)
        
        assert fitted_prompt == prompt
        assert len(fitted_chunks) < len(chunks), f"Expected truncation but got {len(fitted_chunks)} chunks"
        assert len(fitted_chunks) >= 1, "At least one chunk should fit"
        # Highest score chunk should be included first
        assert fitted_chunks[0].content.startswith('a')
        # Second highest should be included
        if len(fitted_chunks) >= 2:
            assert fitted_chunks[1].content.startswith('b')
    
    def test_fit_context_no_space_for_rag(self):
        """Test fitting context when prompt is too long."""
        manager = ContextWindowManager(max_tokens=10)
        
        prompt = "a" * 100  # Very long prompt
        chunks = [
            type('Chunk', (), {'content': 'chunk1', 'score': 0.9})(),
        ]
        
        fitted_prompt, fitted_chunks = manager.fit_context(prompt, chunks)
        
        assert fitted_prompt == prompt
        assert len(fitted_chunks) == 0
    
    def test_get_set_max_tokens(self):
        """Test getting and setting max tokens."""
        manager = ContextWindowManager(max_tokens=1000)
        
        assert manager.get_max_tokens() == 1000
        
        manager.set_max_tokens(2000)
        assert manager.get_max_tokens() == 2000


@pytest.mark.asyncio
async def test_generate_with_context(ollama_client):
    """Test generation with RAG context."""
    ollama_client.current_model = "test-model"
    
    # Create async iterator for streaming response
    async def mock_content_iter():
        yield b'{"response": "Hello", "done": false}'
        yield b'{"response": " World", "done": true}'
    
    async with ollama_client:  # Use context manager to initialize session
        with patch('aiohttp.ClientSession.post') as mock_post:
            # Mock streaming response
            mock_response = AsyncMock()
            mock_response.raise_for_status = MagicMock()
            mock_response.content = mock_content_iter()
            
            mock_post.return_value.__aenter__.return_value = mock_response
            
            tokens = []
            async for token in ollama_client.generate(
                "Test prompt",
                context="Test context",
                stream=True
            ):
                tokens.append(token)
            
            assert tokens == ["Hello", " World"]


@pytest.mark.asyncio
async def test_generate_without_model(ollama_client):
    """Test generation fails when no model is loaded."""
    with pytest.raises(ValueError, match="No model specified"):
        async for _ in ollama_client.generate("Test prompt"):
            pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
