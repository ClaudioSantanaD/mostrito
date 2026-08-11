"""
Code generator with validation and quality checks.

Handles code generation, extraction, validation, and quality assessment.
"""

import logging
import re
from datetime import datetime
from typing import Optional

from .models import CodeGenerationResult
from .prompt_builder import PromptBuilder
from .code_validator import CodeValidator

logger = logging.getLogger(__name__)


class CodeGenerator:
    """
    Generates code with validation and quality checks.
    
    Responsibilities:
    - Build specialized prompts via PromptBuilder
    - Generate code via OllamaClient
    - Extract code from markdown
    - Validate syntax via CodeValidator
    - Assess code quality (comments, structure)
    """
    
    def __init__(
        self,
        ollama_client,
        prompt_builder: Optional[PromptBuilder] = None,
        code_validator: Optional[CodeValidator] = None
    ):
        """
        Initialize code generator.
        
        Args:
            ollama_client: OllamaClient instance for generation
            prompt_builder: PromptBuilder instance (creates default if None)
            code_validator: CodeValidator instance (creates default if None)
        """
        self.ollama_client = ollama_client
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.code_validator = code_validator or CodeValidator()
        
        logger.info("CodeGenerator initialized")
    
    async def generate_code(
        self,
        task_description: str,
        language: str,
        domain: str = "general",
        context: Optional[str] = None,
        model: Optional[str] = None
    ) -> CodeGenerationResult:
        """
        Generate code with validation and quality checks.
        
        Args:
            task_description: Description of the coding task
            language: Programming language (python, golang, bash)
            domain: Technical domain (cybersecurity, networking, general)
            context: Optional RAG context
            model: Optional specific model to use
            
        Returns:
            CodeGenerationResult with generated code and validation
            
        Example:
            >>> result = await generator.generate_code(
            ...     "Create a function to scan ports",
            ...     language="python",
            ...     domain="cybersecurity"
            ... )
            >>> print(result.code)
            >>> print(result.syntax_valid)
        """
        start_time = datetime.now()
        
        # 1. Build specialized prompt
        prompt = self.prompt_builder.build_code_prompt(
            task_description=task_description,
            language=language,
            domain=domain,
            additional_context=context
        )
        
        logger.info(
            f"Generating {language} code for domain '{domain}' "
            f"(prompt length: {len(prompt)} chars)"
        )
        
        # 2. Generate code via Ollama
        code_parts = []
        try:
            async for token in self.ollama_client.generate(
                prompt=prompt,
                context=None,  # Context already in prompt
                model=model,
                stream=True
            ):
                code_parts.append(token)
        except Exception as e:
            logger.error(f"Code generation failed: {e}", exc_info=True)
            return CodeGenerationResult(
                code="",
                language=language,
                syntax_valid=False,
                syntax_errors=[f"Generation failed: {str(e)}"],
                has_comments=False,
                generation_time_ms=0,
                model_used=model or "unknown",
                warnings=["Code generation failed"],
                metadata={"domain": domain, "error": str(e)}
            )
        
        raw_code = "".join(code_parts)
        
        # 3. Extract code from markdown blocks
        code = self._extract_code_from_markdown(raw_code)
        
        # 4. Validate syntax
        validation_result = self.code_validator.validate(code, language)
        
        # 5. Check for comments
        has_comments = self.code_validator.has_comments(code, language)
        
        # 6. Calculate generation time
        generation_time_ms = (datetime.now() - start_time).total_seconds() * 1000
        
        # 7. Collect warnings
        warnings = []
        if not validation_result.valid:
            warnings.append(f"Generated {language} code has syntax errors")
        if not has_comments:
            warnings.append("Generated code lacks comments")
        if validation_result.warnings:
            warnings.extend(validation_result.warnings)
        
        # 8. Build result
        result = CodeGenerationResult(
            code=code,
            language=language,
            syntax_valid=validation_result.valid,
            syntax_errors=validation_result.errors,
            has_comments=has_comments,
            generation_time_ms=generation_time_ms,
            model_used=model or self.ollama_client.current_model or "unknown",
            warnings=warnings,
            metadata={
                "domain": domain,
                "prompt_length": len(prompt),
                "raw_length": len(raw_code),
                "extracted_length": len(code),
                "had_markdown": raw_code != code
            }
        )
        
        logger.info(
            f"Code generation completed: {len(code)} chars, "
            f"valid={validation_result.valid}, "
            f"comments={has_comments}, "
            f"time={generation_time_ms:.0f}ms"
        )
        
        return result
    
    def _extract_code_from_markdown(self, text: str) -> str:
        """
        Extract code from markdown code blocks.
        
        Handles various markdown formats:
        - ```python\ncode\n```
        - ```\ncode\n```
        - Plain code without blocks
        
        Args:
            text: Text potentially containing markdown
            
        Returns:
            Extracted code
        """
        # Try to find code blocks with language specifier
        code_block_pattern = r"```[ \t]*\w*\s*\n(.*?)```"
        matches = re.findall(code_block_pattern, text, re.DOTALL)
        
        if matches:
            # Concatena todos los bloques encontrados separados por saltos de línea
            code = "\n\n".join(match.strip() for match in matches)
            logger.debug(f"Extracted {len(matches)} code blocks from markdown ({len(code)} chars)")
            return code
        
        # No code blocks found, check if text looks like code
        if self._looks_like_code(text):
            logger.debug("No markdown blocks found, treating entire text as code")
            return text.strip()
        
        # Text doesn't look like code, return as-is
        logger.warning("Text doesn't appear to be code or contain code blocks")
        return text.strip()
    
    def _looks_like_code(self, text: str) -> bool:
        """
        Heuristic to determine if text looks like code.
        
        Checks for common code patterns:
        - Function definitions
        - Import statements
        - Indentation
        - Brackets/braces
        
        Args:
            text: Text to check
            
        Returns:
            True if text appears to be code
        """
        code_indicators = [
            r'\bdef\s+\w+\s*\(',  # Python function
            r'\bfunc\s+\w+\s*\(',  # Go function
            r'\bimport\s+',  # Import statement
            r'\bfrom\s+\w+\s+import\s+',  # Python import
            r'^\s{4,}',  # Indentation (4+ spaces)
            r'[{}\[\]()]',  # Brackets/braces
            r'#!/bin/',  # Shebang
        ]
        
        for pattern in code_indicators:
            if re.search(pattern, text, re.MULTILINE):
                return True
        
        return False
    
    def assess_code_quality(self, code: str, language: str) -> dict:
        """
        Assess code quality metrics.
        
        Args:
            code: Source code
            language: Programming language
            
        Returns:
            Dictionary with quality metrics
        """
        lines = code.split('\n')
        non_empty_lines = [l for l in lines if l.strip()]
        
        return {
            "total_lines": len(lines),
            "non_empty_lines": len(non_empty_lines),
            "has_comments": self.code_validator.has_comments(code, language),
            "avg_line_length": sum(len(l) for l in lines) / len(lines) if lines else 0,
            "has_docstrings": '"""' in code or "'''" in code if language == "python" else False,
            "has_error_handling": self._has_error_handling(code, language),
        }
    
    def _has_error_handling(self, code: str, language: str) -> bool:
        """
        Check if code has error handling.
        
        Args:
            code: Source code
            language: Programming language
            
        Returns:
            True if code contains error handling
        """
        if language.lower() == "python":
            return "try:" in code or "except" in code
        elif language.lower() in ("golang", "go"):
            return "if err != nil" in code or "error" in code
        elif language.lower() in ("bash", "shell"):
            return "set -e" in code or "||" in code or "if [" in code
        
        return False
