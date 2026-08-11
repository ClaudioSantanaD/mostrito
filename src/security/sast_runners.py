"""
SAST (Static Application Security Testing) Runners.

This module provides wrappers for external SAST tools:
- Bandit (Python)
- GoSec (Golang)
- ShellCheck (Bash)

Each runner implements the SASTRunner interface and handles:
- Tool installation verification
- Command execution via subprocess
- Output parsing to SecurityWarning objects
- Timeout handling
- Temporary file management
"""

import json
import logging
import os
import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from src.security.pattern_checker import SecurityWarning

logger = logging.getLogger(__name__)


# ============================================================================
# Exceptions
# ============================================================================


class SASTToolNotInstalledError(Exception):
    """Raised when SAST tool is not found in system PATH."""
    
    def __init__(self, tool_name: str, installation_cmd: str):
        self.tool_name = tool_name
        self.installation_cmd = installation_cmd
        super().__init__(
            f"SAST tool '{tool_name}' not found in PATH. "
            f"Install it with: {installation_cmd}"
        )


# ============================================================================
# Configuration
# ============================================================================


@dataclass
class SASTToolConfig:
    """Configuration for SAST tool."""
    tool_path: Optional[str] = None  # Auto-detect if None using shutil.which()
    timeout: int = 30  # seconds
    max_output_size: int = 10 * 1024 * 1024  # 10MB


# ============================================================================
# Base SASTRunner Class
# ============================================================================


class SASTRunner(ABC):
    """
    Base class for SAST tool runners.
    
    This abstract class provides common functionality for invoking external
    SAST tools via subprocess, handling timeouts, and parsing output.
    """
    
    def __init__(self, config: Optional[SASTToolConfig] = None):
        """
        Initialize SAST runner.
        
        Args:
            config: Tool configuration (uses defaults if not provided)
            
        Raises:
            SASTToolNotInstalledError: If tool is not found in PATH
        """
        self.config = config or SASTToolConfig()
        self.tool_name = self._get_tool_name()
        self._check_installation()
        
        logger.debug(f"Initialized {self.tool_name} runner at {self.config.tool_path}")
    
    @abstractmethod
    def _get_tool_name(self) -> str:
        """
        Return the name of the SAST tool.
        
        Returns:
            Tool name (e.g., 'bandit', 'gosec', 'shellcheck')
        """
        pass
    
    @abstractmethod
    def _build_command(self, code_file: str, language: str) -> List[str]:
        """
        Build command to execute SAST tool.
        
        Args:
            code_file: Path to temporary file containing code
            language: Programming language
            
        Returns:
            Command as list of strings (e.g., ['bandit', '-f', 'json', 'file.py'])
        """
        pass
    
    @abstractmethod
    def _parse_output(self, stdout: str, stderr: str, language: str) -> List[SecurityWarning]:
        """
        Parse SAST tool output and convert to SecurityWarnings.
        
        Args:
            stdout: Standard output from tool
            stderr: Standard error from tool
            language: Programming language
            
        Returns:
            List of SecurityWarning objects
        """
        pass
    
    def _check_installation(self) -> bool:
        """
        Check if SAST tool is installed using shutil.which().
        
        Returns:
            True if tool is found
            
        Raises:
            SASTToolNotInstalledError: If tool is not found in PATH
        """
        if self.config.tool_path is None:
            # Auto-detect tool path
            tool_path = shutil.which(self.tool_name)
            if tool_path is None:
                raise SASTToolNotInstalledError(
                    self.tool_name,
                    self._get_installation_command()
                )
            self.config.tool_path = tool_path
        else:
            # Verify provided path exists
            if not Path(self.config.tool_path).exists():
                raise SASTToolNotInstalledError(
                    self.tool_name,
                    self._get_installation_command()
                )
        
        return True
    
    @abstractmethod
    def _get_installation_command(self) -> str:
        """
        Return installation command for the tool.
        
        Returns:
            Installation command string
        """
        pass
    
    def run_analysis(self, code: str, language: str) -> List[SecurityWarning]:
        """
        Run SAST analysis on code.
        
        Process:
        1. Write code to temporary file
        2. Build command
        3. Execute via subprocess with timeout
        4. Parse output
        5. Clean up temp file
        6. Return warnings
        
        Args:
            code: Source code to analyze
            language: Programming language
            
        Returns:
            List of SecurityWarning objects
            
        Raises:
            subprocess.TimeoutExpired: If tool execution exceeds timeout
            Exception: For other execution errors
        """
        temp_fd = None
        temp_file_path = None
        
        try:
            # Step 1: Write code to temporary file
            suffix = self._get_file_suffix(language)
            temp_fd, temp_file_path = tempfile.mkstemp(suffix=suffix, text=True)
            
            with os.fdopen(temp_fd, 'w', encoding='utf-8') as f:
                f.write(code)
            temp_fd = None  # fd closed by fdopen context manager
            
            logger.debug(f"Wrote code to temp file: {temp_file_path}")
            
            # Step 2: Build command
            command = self._build_command(temp_file_path, language)
            
            logger.debug(f"Executing command: {' '.join(command)}")
            
            # Step 3: Execute via subprocess with timeout
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self.config.timeout,
                encoding='utf-8',
                errors='replace'  # Handle encoding errors gracefully
            )
            
            logger.debug(
                f"Command completed with exit code {result.returncode} "
                f"(stdout: {len(result.stdout)} bytes, stderr: {len(result.stderr)} bytes)"
            )
            
            # Step 4: Parse output
            warnings = self._parse_output(result.stdout, result.stderr, language)
            
            logger.info(f"{self.tool_name} found {len(warnings)} warnings")
            
            return warnings
            
        except subprocess.TimeoutExpired:
            logger.error(
                f"{self.tool_name} execution timed out after {self.config.timeout}s"
            )
            raise
            
        except Exception as e:
            logger.error(f"{self.tool_name} execution failed: {e}", exc_info=True)
            raise
            
        finally:
            # Step 5: Clean up temporary file
            if temp_fd is not None:
                try:
                    os.close(temp_fd)
                except Exception:
                    pass
            
            if temp_file_path is not None and os.path.exists(temp_file_path):
                try:
                    os.unlink(temp_file_path)
                    logger.debug(f"Cleaned up temp file: {temp_file_path}")
                except Exception as e:
                    logger.warning(f"Failed to clean up temp file: {e}")
    
    def _get_file_suffix(self, language: str) -> str:
        """
        Get file suffix for language.
        
        Args:
            language: Programming language
            
        Returns:
            File suffix (e.g., '.py', '.go', '.sh')
        """
        suffix_map = {
            'python': '.py',
            'golang': '.go',
            'go': '.go',
            'bash': '.sh',
            'shell': '.sh',
        }
        return suffix_map.get(language.lower(), '.txt')


# ============================================================================
# BanditRunner (Python SAST)
# ============================================================================


class BanditRunner(SASTRunner):
    """
    Runs Bandit for Python code analysis.
    
    Bandit is a tool designed to find common security issues in Python code.
    It scans code and reports issues with severity and confidence levels.
    
    Output format: JSON
    """
    
    def _get_tool_name(self) -> str:
        return "bandit"
    
    def _get_installation_command(self) -> str:
        """Return installation command for Bandit."""
        return "pip install bandit"
    
    def _build_command(self, code_file: str, language: str) -> List[str]:
        """
        Build Bandit command.
        
        Command format: bandit -f json -r <file>
        
        Args:
            code_file: Path to temporary file
            language: Programming language (unused)
            
        Returns:
            Command list
        """
        return [
            "bandit",
            "-f", "json",  # Output format: JSON
            "-r",          # Recursive (works for single files too)
            code_file
        ]
    
    def _parse_output(self, stdout: str, stderr: str, language: str) -> List[SecurityWarning]:
        """
        Parse Bandit JSON output.
        
        Expected format:
        {
          "results": [
            {
              "issue_severity": "HIGH",
              "issue_confidence": "HIGH",
              "issue_text": "Use of exec detected.",
              "line_number": 10,
              "test_id": "B102",
              "test_name": "exec_used",
              ...
            }
          ]
        }
        
        Args:
            stdout: JSON output from Bandit
            stderr: Error output (logged if present)
            language: Programming language
            
        Returns:
            List of SecurityWarning objects
        """
        if stderr:
            logger.debug(f"Bandit stderr: {stderr}")
        
        if not stdout:
            return []
        
        try:
            data = json.loads(stdout)
            results = data.get('results', [])
            
            warnings = []
            for issue in results:
                # Map Bandit severity to system severity
                severity = self._map_severity(issue.get('issue_severity', 'MEDIUM'))
                
                # Extract confidence (convert to float 0.0-1.0)
                confidence_str = issue.get('issue_confidence', 'MEDIUM')
                confidence = self._map_confidence(confidence_str)
                
                # Format category from test_name
                test_name = issue.get('test_name', 'unknown')
                category = test_name.replace('_', ' ').title()
                
                # Build message with test_id
                test_id = issue.get('test_id', '')
                message = f"{test_id}: {issue.get('issue_text', 'Security issue detected')}"
                
                warning = SecurityWarning(
                    severity=severity,
                    category=category,
                    message=message,
                    line_number=issue.get('line_number'),
                    confidence=confidence,
                    suggestion=f"Fix {test_id} - See Bandit docs",
                    tool='bandit'
                )
                warnings.append(warning)
            
            return warnings
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse Bandit JSON output: {e}")
            return []
    
    def _map_severity(self, bandit_severity: str) -> str:
        """
        Map Bandit severity to system severity.
        
        Bandit: HIGH, MEDIUM, LOW
        System: critical, high, medium, low
        
        Args:
            bandit_severity: Bandit severity level
            
        Returns:
            System severity level
        """
        mapping = {
            'HIGH': 'high',
            'MEDIUM': 'medium',
            'LOW': 'low',
        }
        return mapping.get(bandit_severity.upper(), 'medium')
    
    def _map_confidence(self, confidence_str: str) -> float:
        """
        Map Bandit confidence to float.
        
        Args:
            confidence_str: HIGH/MEDIUM/LOW
            
        Returns:
            Confidence value (0.0-1.0)
        """
        mapping = {
            'HIGH': 0.9,
            'MEDIUM': 0.6,
            'LOW': 0.3,
        }
        return mapping.get(confidence_str.upper(), 0.5)


# ============================================================================
# GoSecRunner (Golang SAST)
# ============================================================================


class GoSecRunner(SASTRunner):
    """
    Runs GoSec for Golang code analysis.
    
    GoSec inspects source code for security problems by scanning Go AST.
    
    Output format: JSON
    """
    
    def _get_tool_name(self) -> str:
        return "gosec"
    
    def _get_installation_command(self) -> str:
        """Return installation command for GoSec."""
        return "go install github.com/securego/gosec/v2/cmd/gosec@latest"
    
    def _build_command(self, code_file: str, language: str) -> List[str]:
        """
        Build GoSec command.
        
        Command format: gosec -fmt=json <file>
        
        Args:
            code_file: Path to temporary file
            language: Programming language (unused)
            
        Returns:
            Command list
        """
        return [
            "gosec",
            "-fmt=json",  # Output format: JSON
            code_file
        ]
    
    def _parse_output(self, stdout: str, stderr: str, language: str) -> List[SecurityWarning]:
        """
        Parse GoSec JSON output.
        
        Expected format:
        {
          "Issues": [
            {
              "severity": "HIGH",
              "confidence": "HIGH",
              "details": "SQL string concatenation",
              "line": "15",
              "rule_id": "G201",
              ...
            }
          ]
        }
        
        Args:
            stdout: JSON output from GoSec
            stderr: Error output (logged if present)
            language: Programming language
            
        Returns:
            List of SecurityWarning objects
        """
        if stderr:
            logger.debug(f"GoSec stderr: {stderr}")
        
        if not stdout:
            return []
        
        try:
            data = json.loads(stdout)
            issues = data.get('Issues', [])
            
            warnings = []
            for issue in issues:
                # Map GoSec severity to system severity
                severity = self._map_severity(issue.get('severity', 'MEDIUM'))
                
                # Extract confidence
                confidence_str = issue.get('confidence', 'MEDIUM')
                confidence = self._map_confidence(confidence_str)
                
                # Parse line number (GoSec returns it as string)
                line_str = issue.get('line', '0')
                line_number = int(line_str) if line_str.isdigit() else None
                
                # Build message with rule_id
                rule_id = issue.get('rule_id', '')
                message = f"{rule_id}: {issue.get('details', 'Security issue detected')}"
                
                warning = SecurityWarning(
                    severity=severity,
                    category=rule_id,
                    message=message,
                    line_number=line_number,
                    confidence=confidence,
                    suggestion=f"Fix {rule_id} - See GoSec docs",
                    tool='gosec'
                )
                warnings.append(warning)
            
            return warnings
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse GoSec JSON output: {e}")
            return []
    
    def _map_severity(self, gosec_severity: str) -> str:
        """
        Map GoSec severity to system severity.
        
        GoSec: HIGH, MEDIUM, LOW
        System: critical, high, medium, low
        
        Args:
            gosec_severity: GoSec severity level
            
        Returns:
            System severity level
        """
        mapping = {
            'HIGH': 'high',
            'MEDIUM': 'medium',
            'LOW': 'low',
        }
        return mapping.get(gosec_severity.upper(), 'medium')
    
    def _map_confidence(self, confidence_str: str) -> float:
        """
        Map GoSec confidence to float.
        
        Args:
            confidence_str: HIGH/MEDIUM/LOW
            
        Returns:
            Confidence value (0.0-1.0)
        """
        mapping = {
            'HIGH': 0.9,
            'MEDIUM': 0.6,
            'LOW': 0.3,
        }
        return mapping.get(confidence_str.upper(), 0.5)


# ============================================================================
# ShellCheckRunner (Bash SAST)
# ============================================================================


class ShellCheckRunner(SASTRunner):
    """
    Runs ShellCheck for Bash script analysis.
    
    ShellCheck is a static analysis tool for shell scripts that gives warnings
    and suggestions for bash/sh shell scripts.
    
    Output format: JSON
    """
    
    def _get_tool_name(self) -> str:
        return "shellcheck"
    
    def _get_installation_command(self) -> str:
        """Return installation command for ShellCheck."""
        return "apt-get install shellcheck  # or brew install shellcheck"
    
    def _build_command(self, code_file: str, language: str) -> List[str]:
        """
        Build ShellCheck command.
        
        Command format: shellcheck -f json <file>
        
        Args:
            code_file: Path to temporary file
            language: Programming language (unused)
            
        Returns:
            Command list
        """
        return [
            "shellcheck",
            "-f", "json",  # Output format: JSON
            code_file
        ]
    
    def _parse_output(self, stdout: str, stderr: str, language: str) -> List[SecurityWarning]:
        """
        Parse ShellCheck JSON output.
        
        Expected format:
        [
          {
            "level": "error",
            "message": "Double quote to prevent globbing",
            "line": 5,
            "column": 10,
            "code": 2086,
            ...
          }
        ]
        
        Args:
            stdout: JSON output from ShellCheck
            stderr: Error output (logged if present)
            language: Programming language
            
        Returns:
            List of SecurityWarning objects
        """
        if stderr:
            logger.debug(f"ShellCheck stderr: {stderr}")
        
        if not stdout:
            return []
        
        try:
            issues = json.loads(stdout)
            
            if not isinstance(issues, list):
                logger.error("ShellCheck output is not a list")
                return []
            
            warnings = []
            for issue in issues:
                # Map ShellCheck level to system severity
                level = issue.get('level', 'info')
                severity = self._map_severity(level)
                
                # Build category from code
                code = issue.get('code', 0)
                category = f"SC{code}" if code else 'unknown'
                
                # Build message with code
                message = f"SC{code}: {issue.get('message', 'Shell script issue detected')}"
                
                # Determine if it's security-related (simplified heuristic)
                # ShellCheck codes 20xx are often security-related
                if 2000 <= code < 3000:
                    confidence = 0.8
                else:
                    confidence = 0.6
                
                warning = SecurityWarning(
                    severity=severity,
                    category=category,
                    message=message,
                    line_number=issue.get('line'),
                    confidence=confidence,
                    suggestion=f"Fix SC{code} - See shellcheck.net/wiki/SC{code}",
                    tool='shellcheck'
                )
                warnings.append(warning)
            
            return warnings
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse ShellCheck JSON output: {e}")
            return []
    
    def _map_severity(self, shellcheck_level: str) -> str:
        """
        Map ShellCheck level to system severity.
        
        ShellCheck: error, warning, info, style
        System: critical, high, medium, low
        
        Args:
            shellcheck_level: ShellCheck level
            
        Returns:
            System severity level
        """
        mapping = {
            'error': 'high',
            'warning': 'medium',
            'info': 'low',
            'style': 'low',
        }
        return mapping.get(shellcheck_level.lower(), 'medium')


# ============================================================================
# Utility Functions
# ============================================================================


def check_all_tools() -> dict:
    """
    Check installation status of all SAST tools.
    
    Returns:
        Dictionary mapping tool name to status ('installed' or 'not installed')
    """
    tools = ['bandit', 'gosec', 'shellcheck']
    status = {}
    
    for tool in tools:
        tool_path = shutil.which(tool)
        status[tool] = 'installed' if tool_path else 'not installed'
    
    return status
