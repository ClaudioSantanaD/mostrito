"""
Unit tests for LLMVulnAnalyzer.

These tests mock OllamaClient to avoid requiring a running Ollama instance.
"""

import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, patch
from src.security.llm_vuln_analyzer import LLMVulnAnalyzer
from src.security.pattern_checker import SecurityWarning


@pytest.fixture
def mock_ollama_client():
    """Mock OllamaClient for testing."""
    client = Mock()
    client.generate = AsyncMock()
    return client


@pytest.mark.asyncio
async def test_analyze_code_python(mock_ollama_client):
    """Test analyze_code with valid Python code and JSON response."""
    # Mock LLM response with valid JSON
    mock_response = '''[
  {
    "severity": "HIGH",
    "line": 5,
    "description": "Use of eval() detected",
    "suggestion": "Use ast.literal_eval() instead"
  }
]'''
    
    async def mock_generate(*args, **kwargs):
        yield mock_response
    
    mock_ollama_client.generate = mock_generate
    
    # Create analyzer with mocked client
    analyzer = LLMVulnAnalyzer(ollama_client=mock_ollama_client)
    
    # Test code
    code = "result = eval(user_input)"
    warnings = await analyzer.analyze_code(code, "python")
    
    # Assertions
    assert len(warnings) == 1
    assert warnings[0].severity == "high"
    assert warnings[0].tool == "llm_analyzer"
    assert warnings[0].line_number == 5
    assert "eval()" in warnings[0].message
    assert warnings[0].confidence == 0.8


@pytest.mark.asyncio
async def test_parse_llm_response_valid_json(mock_ollama_client):
    """Test parse_llm_response with valid JSON array."""
    analyzer = LLMVulnAnalyzer(ollama_client=mock_ollama_client)
    
    response = '''[
  {
    "severity": "CRITICAL",
    "line": 10,
    "description": "SQL injection vulnerability",
    "suggestion": "Use parameterized queries"
  },
  {
    "severity": "MEDIUM",
    "line": 20,
    "description": "Hardcoded credential",
    "suggestion": "Use environment variables"
  }
]'''
    
    warnings = analyzer._parse_llm_response(response, "python")
    
    assert len(warnings) == 2
    assert warnings[0].severity == "critical"
    assert warnings[0].line_number == 10
    assert warnings[1].severity == "medium"
    assert warnings[1].line_number == 20
    assert all(w.tool == "llm_analyzer" for w in warnings)


@pytest.mark.asyncio
async def test_parse_llm_response_markdown_wrapped(mock_ollama_client):
    """Test parse_llm_response with JSON wrapped in markdown code block."""
    analyzer = LLMVulnAnalyzer(ollama_client=mock_ollama_client)
    
    response = '''Here are the vulnerabilities I found:

```json
[
  {
    "severity": "HIGH",
    "line": 15,
    "description": "Command injection risk",
    "suggestion": "Validate user input"
  }
]
```

These should be fixed immediately.'''
    
    warnings = analyzer._parse_llm_response(response, "bash")
    
    assert len(warnings) == 1
    assert warnings[0].severity == "high"
    assert warnings[0].line_number == 15


@pytest.mark.asyncio
async def test_parse_llm_response_malformed_json(mock_ollama_client):
    """Test parse_llm_response with malformed JSON returns empty list."""
    analyzer = LLMVulnAnalyzer(ollama_client=mock_ollama_client)
    
    # Malformed JSON (missing closing bracket)
    response = '''[
  {
    "severity": "HIGH",
    "line": 5
  '''
    
    warnings = analyzer._parse_llm_response(response, "python")
    
    # Should return empty list on malformed JSON
    assert warnings == []


@pytest.mark.asyncio
async def test_analyze_code_timeout(mock_ollama_client):
    """Test analyze_code handles timeout gracefully."""
    async def mock_generate_timeout(*args, **kwargs):
        await asyncio.sleep(100)  # Simulate long delay
        yield "never reaches here"
    
    mock_ollama_client.generate = mock_generate_timeout
    
    # Create analyzer with short timeout
    analyzer = LLMVulnAnalyzer(ollama_client=mock_ollama_client, timeout=1)
    
    code = "some code"
    warnings = await analyzer.analyze_code(code, "python")
    
    # Should return empty list on timeout
    assert warnings == []


@pytest.mark.asyncio
async def test_analyze_code_ollama_unavailable(mock_ollama_client):
    """Test analyze_code handles Ollama connection error."""
    async def mock_generate_error(*args, **kwargs):
        raise ConnectionError("Ollama not available")
        yield  # This line is never reached, but makes it an async generator
    
    mock_ollama_client.generate = mock_generate_error
    
    analyzer = LLMVulnAnalyzer(ollama_client=mock_ollama_client)
    
    code = "some code"
    warnings = await analyzer.analyze_code(code, "python")
    
    # Should return empty list on connection error
    assert warnings == []


@pytest.mark.asyncio
async def test_analyze_code_empty_array_response(mock_ollama_client):
    """Test analyze_code with LLM returning empty array (no vulnerabilities)."""
    mock_response = "[]"
    
    async def mock_generate(*args, **kwargs):
        yield mock_response
    
    mock_ollama_client.generate = mock_generate
    
    analyzer = LLMVulnAnalyzer(ollama_client=mock_ollama_client)
    
    code = "print('hello world')"  # Safe code
    warnings = await analyzer.analyze_code(code, "python")
    
    # Should return empty list (no vulnerabilities found)
    assert warnings == []


@pytest.mark.asyncio
async def test_build_prompt_truncation(mock_ollama_client):
    """Test build_prompt truncates very long code to fit context window."""
    analyzer = LLMVulnAnalyzer(
        ollama_client=mock_ollama_client,
        max_tokens=1000  # Small window for testing
    )
    
    # Generate very long code (> max_tokens * 3 chars)
    long_code = "x = 1\n" * 10000  # ~60K chars
    
    prompt = analyzer._build_prompt(long_code, "python")
    
    # Prompt should be truncated
    assert len(prompt) < len(long_code)
    assert "(truncated)" in prompt


@pytest.mark.asyncio
async def test_analyze_code_multiple_vulnerabilities(mock_ollama_client):
    """Test analyze_code with multiple vulnerabilities detected."""
    mock_response = '''[
  {
    "severity": "CRITICAL",
    "line": 10,
    "description": "SQL injection via string concatenation",
    "suggestion": "Use parameterized queries with placeholders"
  },
  {
    "severity": "HIGH",
    "line": 15,
    "description": "Command injection via os.system()",
    "suggestion": "Use subprocess with shell=False"
  },
  {
    "severity": "MEDIUM",
    "line": 20,
    "description": "Weak cryptographic algorithm (MD5)",
    "suggestion": "Use SHA-256 or stronger"
  }
]'''
    
    async def mock_generate(*args, **kwargs):
        yield mock_response
    
    mock_ollama_client.generate = mock_generate
    
    analyzer = LLMVulnAnalyzer(ollama_client=mock_ollama_client)
    
    code = """
import os
query = "SELECT * FROM users WHERE id = '" + user_id + "'"
os.system("ls " + user_input)
hash = md5(password)
"""
    
    warnings = await analyzer.analyze_code(code, "python")
    
    assert len(warnings) == 3
    assert warnings[0].severity == "critical"
    assert warnings[1].severity == "high"
    assert warnings[2].severity == "medium"
    assert all(w.confidence == 0.8 for w in warnings)
    assert all(w.tool == "llm_analyzer" for w in warnings)


@pytest.mark.asyncio
async def test_analyze_code_no_json_in_response(mock_ollama_client):
    """Test analyze_code when LLM response doesn't contain JSON."""
    mock_response = "I couldn't find any vulnerabilities in this code."
    
    async def mock_generate(*args, **kwargs):
        yield mock_response
    
    mock_ollama_client.generate = mock_generate
    
    analyzer = LLMVulnAnalyzer(ollama_client=mock_ollama_client)
    
    code = "print('hello')"
    warnings = await analyzer.analyze_code(code, "python")
    
    # Should return empty list when no JSON found
    assert warnings == []


@pytest.mark.asyncio
async def test_llm_analyzer_different_languages(mock_ollama_client):
    """Test LLM analyzer works with different programming languages."""
    mock_response = '''[
  {
    "severity": "HIGH",
    "line": 8,
    "description": "Unquoted variable in bash",
    "suggestion": "Quote variables: \\"$var\\""
  }
]'''
    
    async def mock_generate(*args, **kwargs):
        yield mock_response
    
    mock_ollama_client.generate = mock_generate
    
    analyzer = LLMVulnAnalyzer(ollama_client=mock_ollama_client)
    
    # Test with bash
    bash_code = "rm -rf $user_input"
    warnings = await analyzer.analyze_code(bash_code, "bash")
    
    assert len(warnings) == 1
    assert warnings[0].severity == "high"
    
    # Test with golang
    go_code = 'query := "SELECT * FROM users WHERE id = " + userId'
    warnings = await analyzer.analyze_code(go_code, "golang")
    
    assert len(warnings) == 1
