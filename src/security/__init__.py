"""
Security module for vulnerability detection and code analysis.

This module provides vulnerability scanning capabilities using both
ML-based detection (SecureBERT2.0) and rule-based pattern matching.
"""

from src.security.vulnerability_scanner import VulnerabilityScanner, SecurityWarning
from src.security.pattern_checker import SecurityPatternChecker

__all__ = [
    "VulnerabilityScanner",
    "SecurityWarning",
    "SecurityPatternChecker",
]
