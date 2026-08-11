"""
Rule-based security pattern checker for dangerous code patterns.

This module implements SecurityPatternChecker which detects known dangerous
patterns in Python, Bash, and Go code using regular expressions.
"""

import logging
import re
from typing import List, Tuple
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class SecurityWarning:
    """Warning de seguridad encontrado en código."""
    severity: str  # 'low', 'medium', 'high', 'critical'
    category: str  # 'sql_injection', 'xss', 'command_injection', etc.
    message: str
    line_number: Optional[int] = None
    confidence: float = 1.0
    suggestion: Optional[str] = None
    tool: str = "pattern_checker"  # Track which layer/tool detected it


class SecurityPatternChecker:
    """Checker de patrones peligrosos basado en reglas."""
    
    def __init__(self):
        """Initialize SecurityPatternChecker with SAST runners."""
        # Import here to avoid circular dependencies
        try:
            from src.security.sast_runners import (
                BanditRunner,
                GoSecRunner,
                ShellCheckRunner,
                SASTToolNotInstalledError
            )
            
            # Initialize SAST runners for different languages
            self.sast_runners = {
                'python': BanditRunner(),
                'golang': GoSecRunner(),
                'go': GoSecRunner(),
                'bash': ShellCheckRunner(),
                'shell': ShellCheckRunner(),
            }
            self.SASTToolNotInstalledError = SASTToolNotInstalledError
            logger.debug("SAST runners initialized successfully")
        except Exception as e:
            logger.warning(f"Failed to initialize SAST runners: {e}")
            self.sast_runners = {}
            self.SASTToolNotInstalledError = None
    
    # Pattern format: (regex, category, severity, suggestion)
    DANGEROUS_PATTERNS = {
        'python': [
            (r'eval\s*\(', 'eval() usage', 'high', 'Avoid eval(), use ast.literal_eval() for safe evaluation'),
            (r'exec\s*\(', 'exec() usage', 'high', 'Avoid exec(), refactor code to use safer alternatives'),
            (r'pickle\.loads?\s*\(', 'Unsafe deserialization', 'critical', 'Use json instead of pickle for untrusted data'),
            (r'subprocess\.(?:call|run|Popen)\s*\([^)]*shell\s*=\s*True', 'Shell injection risk', 'critical', 'Use shell=False and pass command as list'),
            (r'os\.system\s*\(', 'Command injection risk', 'high', 'Use subprocess with shell=False instead of os.system()'),
            (r'__import__\s*\(', 'Dynamic import', 'medium', 'Avoid dynamic imports with user input'),
            (r'compile\s*\(', 'Code compilation', 'high', 'Avoid compiling user-provided code'),
            (r'input\s*\([^)]*\)\s*(?!.*(?:int|float|str)\s*\()', 'Unvalidated input', 'medium', 'Validate and sanitize user input'),
        ],
        'bash': [
            (r'rm\s+-rf\s+/', 'Dangerous rm command', 'critical', 'Add safety checks and avoid hardcoded paths'),
            (r'\$\{[^}]*\}|\$[a-zA-Z_][a-zA-Z0-9_]*', 'Unquoted variable', 'medium', 'Quote variables to prevent word splitting: "$var"'),
            (r'eval\s+', 'eval usage', 'high', 'Avoid eval in bash, use direct command execution'),
            (r'curl\s+[^|]*\|\s*(?:bash|sh)', 'Curl pipe to shell', 'critical', 'Download and inspect scripts before execution'),
            (r'wget\s+[^|]*\|\s*(?:bash|sh)', 'Wget pipe to shell', 'critical', 'Download and inspect scripts before execution'),
            (r'>\s*/dev/(?:sda|hda|nvme)', 'Writing to disk device', 'critical', 'Avoid writing directly to disk devices'),
            (r'chmod\s+777', 'Overly permissive permissions', 'high', 'Use minimal required permissions (e.g., 755, 644)'),
            (r':\s*>\s*[^&]', 'File truncation', 'medium', 'Ensure file truncation is intentional'),
        ],
        'golang': [
            (r'exec\.Command\s*\([^)]*\)', 'Command execution', 'medium', 'Validate and sanitize command arguments'),
            (r'sql\.(?:Query|Exec)\s*\([^)]*\+', 'SQL concatenation', 'high', 'Use parameterized queries with placeholders'),
            (r'(?:SELECT|INSERT|UPDATE|DELETE|FROM|WHERE)[^"\']*"\s*\+', 'SQL string concatenation', 'high', 'Use parameterized queries with placeholders'),
            (r'unsafe\.Pointer', 'Unsafe pointer operation', 'high', 'Avoid unsafe package unless absolutely necessary'),
            (r'reflect\.', 'Reflection usage', 'low', 'Use reflection carefully, prefer type-safe alternatives'),
            (r'os\.(?:Chmod|Chown)\s*\([^)]*0777', 'Overly permissive permissions', 'high', 'Use minimal required permissions'),
            (r'ioutil\.ReadFile\s*\([^)]*\+', 'Path concatenation', 'medium', 'Use filepath.Join() to prevent path traversal'),
            (r'http\.Get\s*\([^)]*\+', 'URL concatenation', 'medium', 'Use url.Parse() and proper URL construction'),
        ],
        'go': [  # Alias for golang
            (r'exec\.Command\s*\([^)]*\)', 'Command execution', 'medium', 'Validate and sanitize command arguments'),
            (r'sql\.(?:Query|Exec)\s*\([^)]*\+', 'SQL concatenation', 'high', 'Use parameterized queries with placeholders'),
            (r'(?:SELECT|INSERT|UPDATE|DELETE|FROM|WHERE)[^"\']*"\s*\+', 'SQL string concatenation', 'high', 'Use parameterized queries with placeholders'),
            (r'unsafe\.Pointer', 'Unsafe pointer operation', 'high', 'Avoid unsafe package unless absolutely necessary'),
            (r'reflect\.', 'Reflection usage', 'low', 'Use reflection carefully, prefer type-safe alternatives'),
            (r'os\.(?:Chmod|Chown)\s*\([^)]*0777', 'Overly permissive permissions', 'high', 'Use minimal required permissions'),
            (r'ioutil\.ReadFile\s*\([^)]*\+', 'Path concatenation', 'medium', 'Use filepath.Join() to prevent path traversal'),
            (r'http\.Get\s*\([^)]*\+', 'URL concatenation', 'medium', 'Use url.Parse() and proper URL construction'),
        ],
    }
    
    def check_patterns(self, code: str, language: str) -> List[SecurityWarning]:
        """
        Verifica patrones peligrosos en código.
        
        Args:
            code: Código fuente a analizar
            language: Lenguaje de programación ('python', 'bash', 'golang', 'go')
            
        Returns:
            Lista de SecurityWarning encontrados
        """
        warnings = []
        
        # Normalize language name
        language_normalized = language.lower()
        
        # Get patterns for this language
        patterns = self.DANGEROUS_PATTERNS.get(language_normalized, [])
        
        if not patterns:
            # No patterns defined for this language
            return warnings
        
        # Check each pattern
        for pattern, category, severity, suggestion in patterns:
            try:
                matches = re.finditer(pattern, code, re.IGNORECASE)
                for match in matches:
                    line_num = code[:match.start()].count('\n') + 1
                    warnings.append(SecurityWarning(
                        severity=severity,
                        category=category,
                        message=f'{category} detected at line {line_num}',
                        line_number=line_num,
                        confidence=1.0,
                        suggestion=suggestion
                    ))
            except re.error as e:
                # Skip invalid regex patterns
                continue
        
        return warnings
    
    def get_supported_languages(self) -> List[str]:
        """
        Retorna lista de lenguajes soportados.
        
        Returns:
            Lista de nombres de lenguajes soportados
        """
        return list(self.DANGEROUS_PATTERNS.keys())
    
    def run_sast_analysis(self, code: str, language: str) -> List[SecurityWarning]:
        """
        Run SAST analysis using appropriate tool for the language.
        
        Args:
            code: Source code to analyze
            language: Programming language ('python', 'golang', 'go', 'bash', 'shell')
            
        Returns:
            List of SecurityWarning from SAST tool, empty list if tool not available
        """
        import time
        
        # Normalize language name
        language_normalized = language.lower()
        
        # Check if SAST runners are available
        if not self.sast_runners:
            logger.warning("SAST runners not initialized, skipping SAST analysis")
            return []
        
        # Select appropriate runner
        runner = self.sast_runners.get(language_normalized)
        
        if runner is None:
            logger.warning(
                f"No SAST runner available for language '{language}'. "
                f"Supported languages: {list(self.sast_runners.keys())}"
            )
            return []
        
        # Run SAST analysis with timing
        start_time = time.time()
        logger.info(f"Starting SAST analysis for {language_normalized} code using {runner.tool_name}")
        
        try:
            warnings = runner.run_analysis(code, language_normalized)
            execution_time = time.time() - start_time
            
            logger.info(
                f"SAST analysis completed in {execution_time:.2f}s: "
                f"found {len(warnings)} issues with {runner.tool_name}"
            )
            
            return warnings
            
        except Exception as e:
            # Check if it's a SASTToolNotInstalledError
            if self.SASTToolNotInstalledError and isinstance(e, self.SASTToolNotInstalledError):
                logger.warning(
                    f"SAST tool not installed: {e}. "
                    f"Skipping SAST analysis for {language_normalized}. "
                    f"Install the tool to enable SAST checks."
                )
                return []
            else:
                # General exception
                execution_time = time.time() - start_time
                logger.error(
                    f"SAST analysis failed after {execution_time:.2f}s: {e}",
                    exc_info=True
                )
                return []

