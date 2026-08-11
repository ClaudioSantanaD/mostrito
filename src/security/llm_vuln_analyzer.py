"""
LLM-based vulnerability analyzer using Qwen-Coder-1.5B.

This module provides deep semantic vulnerability analysis using local LLM models
via Ollama. It's designed as an optional Layer 3 in the hybrid vulnerability
scanning architecture.
"""

import logging
import re
import json
from typing import List, Dict, Optional
from src.inference.ollama_client import OllamaClient
from src.inference.models import OllamaConfig
from src.security.pattern_checker import SecurityWarning

logger = logging.getLogger(__name__)


class LLMVulnAnalyzer:
    """LLM-based vulnerability analyzer using Qwen-Coder-1.5B."""
    
    def __init__(
        self,
        model_name: str = "qwen2.5-coder:1.5b",
        ollama_client: Optional[OllamaClient] = None,
        max_tokens: int = 32768,
        timeout: int = 60
    ):
        """
        Initialize LLM vulnerability analyzer.
        
        Args:
            model_name: Ollama model to use (default: qwen2.5-coder:1.5b)
            ollama_client: Optional OllamaClient instance (creates new if None)
            max_tokens: Maximum context window size
            timeout: Timeout for LLM requests in seconds
        """
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.timeout = timeout
        
        # Initialize or use provided Ollama client
        if ollama_client is None:
            config = OllamaConfig(
                base_url="http://localhost:11434",
                timeout=timeout,
                available_models=[model_name],
                generation_params={
                    "temperature": 0.1,  # Baja temperatura para análisis determinista
                    "num_predict": 4096
                }
            )
            self.ollama_client = OllamaClient(config)
        else:
            self.ollama_client = ollama_client
        
        # Load prompt templates
        self.prompts = self._load_prompts()
        
        logger.info(f"LLMVulnAnalyzer initialized with model {model_name}")
    
    def _load_prompts(self) -> Dict[str, str]:
        """Load prompt templates for different languages."""
        base_template = """You are a security expert analyzing {language} code for vulnerabilities.

Code to analyze:
```{language}
{code}
```

Identify all security vulnerabilities in the code above.
For each vulnerability found, provide:
1. Severity (CRITICAL/HIGH/MEDIUM/LOW)
2. Line number (if applicable)
3. Description of the vulnerability
4. Suggested fix

Format your response as a JSON array:
[
  {{
    "severity": "HIGH",
    "line": 15,
    "description": "SQL injection risk due to string concatenation",
    "suggestion": "Use parameterized queries instead"
  }}
]

If no vulnerabilities found, return empty array: []"""

        return {
            'python': base_template,
            'golang': base_template,
            'go': base_template,
            'bash': base_template,
            'shell': base_template,
            'default': base_template
        }
    
    def _build_prompt(self, code: str, language: str) -> str:
        """
        Build analysis prompt for specific code and language.
        
        Args:
            code: Source code to analyze
            language: Programming language
            
        Returns:
            Formatted prompt string
        """
        language_normalized = language.lower()
        template = self.prompts.get(language_normalized, self.prompts['default'])
        
        # Truncate code if exceeds max_tokens (rough estimation: 1 token ≈ 4 chars)
        max_code_chars = self.max_tokens * 3  # Conservative estimate
        if len(code) > max_code_chars:
            logger.warning(
                f"Code exceeds max tokens ({len(code)} chars > {max_code_chars}), "
                f"truncating to fit context window"
            )
            code = code[:max_code_chars] + "\n# ... (truncated)"
        
        return template.format(language=language_normalized, code=code)
    
    async def analyze_code(self, code: str, language: str) -> List[SecurityWarning]:
        """
        Analyze code for vulnerabilities using LLM.
        
        Args:
            code: Source code to analyze
            language: Programming language
            
        Returns:
            List of SecurityWarning objects
        """
        import asyncio
        
        try:
            # Build prompt
            prompt = self._build_prompt(code, language)
            
            # Generate response from LLM
            logger.debug(f"Starting LLM analysis for {language} code")
            
            # Collect streamed response
            full_response = ""
            async for token in self.ollama_client.generate(
                prompt=prompt,
                model=self.model_name,
                stream=True
            ):
                full_response += token
            
            logger.debug(f"LLM response received: {len(full_response)} chars")
            
            # Parse response
            warnings = self._parse_llm_response(full_response, language)
            
            logger.info(f"LLM analysis completed: found {len(warnings)} vulnerabilities")
            return warnings
            
        except asyncio.TimeoutError:
            logger.warning(f"LLM analysis timed out after {self.timeout}s")
            return []
        except ConnectionError as e:
            logger.error(f"LLM analysis failed - Ollama unavailable: {e}")
            return []
        except Exception as e:
            logger.error(f"LLM analysis failed with unexpected error: {e}", exc_info=True)
            return []
    
    def _parse_llm_response(self, response: str, language: str) -> List[SecurityWarning]:
        """
        Parse LLM JSON response into SecurityWarnings.
        
        Args:
            response: Raw LLM response text
            language: Programming language
            
        Returns:
            List of SecurityWarning objects
        """
        warnings = []
        
        try:
            # Try to extract JSON from response (may be wrapped in markdown)
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            
            if json_match:
                json_str = json_match.group(0)
                vulnerabilities = json.loads(json_str)
                
                # Convert each vulnerability to SecurityWarning
                for vuln in vulnerabilities:
                    severity = vuln.get('severity', 'MEDIUM').lower()
                    
                    warning = SecurityWarning(
                        severity=severity,
                        category='llm_detected_vulnerability',
                        message=vuln.get('description', 'Vulnerability detected by LLM'),
                        line_number=vuln.get('line'),
                        confidence=0.8,  # LLM tiene menor confidence que SAST
                        suggestion=vuln.get('suggestion'),
                        tool='llm_analyzer'
                    )
                    warnings.append(warning)
                
                logger.debug(f"Parsed {len(warnings)} vulnerabilities from LLM response")
            else:
                logger.warning("No JSON array found in LLM response")
                logger.debug(f"LLM response: {response[:500]}")  # Log first 500 chars
                
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse LLM response as JSON: {e}")
            logger.debug(f"Response: {response[:500]}")
            return []
        except Exception as e:
            logger.error(f"Unexpected error parsing LLM response: {e}", exc_info=True)
            return []
        
        return warnings
