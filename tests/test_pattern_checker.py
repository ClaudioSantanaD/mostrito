"""
Tests for SecurityPatternChecker with SAST integration.

This module tests:
- SAST analysis integration (Task 2.2)
- Pattern matching functionality (existing)
"""

import logging
import pytest
from unittest.mock import Mock, patch, MagicMock
from src.security.pattern_checker import SecurityPatternChecker, SecurityWarning


class TestSecurityPatternCheckerSAST:
    """Tests for SAST integration in SecurityPatternChecker."""
    
    @pytest.fixture
    def pattern_checker(self):
        """Create SecurityPatternChecker instance with mocked SAST runners."""
        with patch('src.security.sast_runners.BanditRunner') as mock_bandit, \
             patch('src.security.sast_runners.GoSecRunner') as mock_gosec, \
             patch('src.security.sast_runners.ShellCheckRunner') as mock_shellcheck:
            
            # Create mock runners
            mock_bandit_instance = Mock()
            mock_bandit_instance.tool_name = "bandit"
            mock_bandit.return_value = mock_bandit_instance
            
            mock_gosec_instance = Mock()
            mock_gosec_instance.tool_name = "gosec"
            mock_gosec.return_value = mock_gosec_instance
            
            mock_shellcheck_instance = Mock()
            mock_shellcheck_instance.tool_name = "shellcheck"
            mock_shellcheck.return_value = mock_shellcheck_instance
            
            checker = SecurityPatternChecker()
            
            # Store mocks for test access
            checker._mock_bandit = mock_bandit_instance
            checker._mock_gosec = mock_gosec_instance
            checker._mock_shellcheck = mock_shellcheck_instance
            
            yield checker
    
    def test_run_sast_analysis_python(self, pattern_checker):
        """Test SAST analysis with Python code using BanditRunner."""
        # Arrange
        python_code = "import pickle\ndata = pickle.loads(user_input)"
        expected_warnings = [
            SecurityWarning(
                severity='high',
                category='pickle_usage',
                message='Use of pickle detected at line 2',
                line_number=2,
                confidence=1.0,
                suggestion='Use json instead of pickle',
                tool='bandit'
            )
        ]
        pattern_checker._mock_bandit.run_analysis.return_value = expected_warnings
        
        # Act
        warnings = pattern_checker.run_sast_analysis(python_code, 'python')
        
        # Assert
        assert len(warnings) == 1
        assert warnings[0].severity == 'high'
        assert warnings[0].category == 'pickle_usage'
        assert warnings[0].tool == 'bandit'
        pattern_checker._mock_bandit.run_analysis.assert_called_once_with(python_code, 'python')
    
    def test_run_sast_analysis_golang(self, pattern_checker):
        """Test SAST analysis with Golang code using GoSecRunner."""
        # Arrange
        go_code = 'query := "SELECT * FROM users WHERE id = " + userInput'
        expected_warnings = [
            SecurityWarning(
                severity='high',
                category='G201',
                message='SQL string concatenation (G201)',
                line_number=1,
                confidence=1.0,
                suggestion='Use parameterized queries with placeholders',
                tool='gosec'
            )
        ]
        pattern_checker._mock_gosec.run_analysis.return_value = expected_warnings
        
        # Act
        warnings = pattern_checker.run_sast_analysis(go_code, 'golang')
        
        # Assert
        assert len(warnings) == 1
        assert warnings[0].severity == 'high'
        assert warnings[0].category == 'G201'
        assert warnings[0].tool == 'gosec'
        pattern_checker._mock_gosec.run_analysis.assert_called_once_with(go_code, 'golang')
    
    def test_run_sast_analysis_bash(self, pattern_checker):
        """Test SAST analysis with Bash code using ShellCheckRunner."""
        # Arrange
        bash_code = '#!/bin/bash\nrm -rf $path'
        expected_warnings = [
            SecurityWarning(
                severity='medium',
                category='SC2086',
                message='Double quote to prevent globbing (SC2086)',
                line_number=2,
                confidence=1.0,
                suggestion='Quote variables to prevent word splitting: "$var"',
                tool='shellcheck'
            )
        ]
        pattern_checker._mock_shellcheck.run_analysis.return_value = expected_warnings
        
        # Act
        warnings = pattern_checker.run_sast_analysis(bash_code, 'bash')
        
        # Assert
        assert len(warnings) == 1
        assert warnings[0].severity == 'medium'
        assert warnings[0].category == 'SC2086'
        assert warnings[0].tool == 'shellcheck'
        pattern_checker._mock_shellcheck.run_analysis.assert_called_once_with(bash_code, 'bash')
    
    def test_run_sast_analysis_unsupported_language(self, pattern_checker):
        """Test SAST analysis with unsupported language returns empty list."""
        # Arrange
        code = "some code"
        language = "rust"  # Not supported
        
        # Act
        warnings = pattern_checker.run_sast_analysis(code, language)
        
        # Assert
        assert warnings == []
        # Verify no runner was called
        pattern_checker._mock_bandit.run_analysis.assert_not_called()
        pattern_checker._mock_gosec.run_analysis.assert_not_called()
        pattern_checker._mock_shellcheck.run_analysis.assert_not_called()
    
    def test_run_sast_analysis_tool_not_installed(self, pattern_checker):
        """Test graceful degradation when SAST tool is not installed."""
        # Arrange
        python_code = "eval(user_input)"
        
        # Create mock exception
        from src.security.sast_runners import SASTToolNotInstalledError
        pattern_checker._mock_bandit.run_analysis.side_effect = SASTToolNotInstalledError(
            'bandit',
            'pip install bandit'
        )
        
        # Act
        warnings = pattern_checker.run_sast_analysis(python_code, 'python')
        
        # Assert
        assert warnings == []
        pattern_checker._mock_bandit.run_analysis.assert_called_once()
    
    def test_run_sast_analysis_logging(self, pattern_checker, caplog):
        """Test that SAST analysis logs execution details."""
        # Arrange
        python_code = "import os"
        pattern_checker._mock_bandit.run_analysis.return_value = []
        
        # Act
        with caplog.at_level(logging.INFO):
            pattern_checker.run_sast_analysis(python_code, 'python')
        
        # Assert - Check for logging messages
        assert any('Starting SAST analysis' in record.message for record in caplog.records)
        assert any('SAST analysis completed' in record.message for record in caplog.records)
        assert any('bandit' in record.message for record in caplog.records)
    
    def test_run_sast_analysis_general_exception(self, pattern_checker, caplog):
        """Test handling of general exceptions during SAST analysis."""
        # Arrange
        python_code = "some code"
        pattern_checker._mock_bandit.run_analysis.side_effect = RuntimeError("Unexpected error")
        
        # Act
        with caplog.at_level(logging.ERROR):
            warnings = pattern_checker.run_sast_analysis(python_code, 'python')
        
        # Assert
        assert warnings == []
        assert any('SAST analysis failed' in record.message for record in caplog.records)
    
    def test_run_sast_analysis_language_normalization(self, pattern_checker):
        """Test that language names are normalized to lowercase."""
        # Arrange
        python_code = "import pickle"
        pattern_checker._mock_bandit.run_analysis.return_value = []
        
        # Act - Test with uppercase
        pattern_checker.run_sast_analysis(python_code, 'PYTHON')
        
        # Assert - Should call with normalized lowercase
        pattern_checker._mock_bandit.run_analysis.assert_called_once_with(python_code, 'python')
    
    def test_run_sast_analysis_go_alias(self, pattern_checker):
        """Test that 'go' language alias maps to GoSecRunner."""
        # Arrange
        go_code = "exec.Command(userInput)"
        expected_warnings = [
            SecurityWarning(
                severity='medium',
                category='G204',
                message='Command execution',
                line_number=1,
                confidence=1.0,
                suggestion='Validate and sanitize command arguments',
                tool='gosec'
            )
        ]
        pattern_checker._mock_gosec.run_analysis.return_value = expected_warnings
        
        # Act
        warnings = pattern_checker.run_sast_analysis(go_code, 'go')
        
        # Assert
        assert len(warnings) == 1
        assert warnings[0].tool == 'gosec'
        pattern_checker._mock_gosec.run_analysis.assert_called_once_with(go_code, 'go')
    
    def test_run_sast_analysis_shell_alias(self, pattern_checker):
        """Test that 'shell' language alias maps to ShellCheckRunner."""
        # Arrange
        shell_code = "#!/bin/sh\nrm $file"
        pattern_checker._mock_shellcheck.run_analysis.return_value = []
        
        # Act
        pattern_checker.run_sast_analysis(shell_code, 'shell')
        
        # Assert
        pattern_checker._mock_shellcheck.run_analysis.assert_called_once_with(shell_code, 'shell')


class TestSecurityPatternCheckerExisting:
    """Tests for existing pattern matching functionality (regression tests)."""
    
    def test_check_patterns_python_eval(self):
        """Test detection of eval() in Python code."""
        # Arrange
        checker = SecurityPatternChecker()
        code = "result = eval(user_input)"
        
        # Act
        warnings = checker.check_patterns(code, 'python')
        
        # Assert
        assert len(warnings) > 0
        assert any(w.category == 'eval() usage' for w in warnings)
        assert any(w.severity == 'high' for w in warnings)
    
    def test_check_patterns_bash_rm_rf(self):
        """Test detection of dangerous rm -rf in Bash."""
        # Arrange
        checker = SecurityPatternChecker()
        code = "rm -rf /"
        
        # Act
        warnings = checker.check_patterns(code, 'bash')
        
        # Assert
        assert len(warnings) > 0
        assert any(w.category == 'Dangerous rm command' for w in warnings)
        assert any(w.severity == 'critical' for w in warnings)
    
    def test_check_patterns_golang_sql_injection(self):
        """Test detection of SQL injection in Golang."""
        # Arrange
        checker = SecurityPatternChecker()
        code = 'query := "SELECT * FROM users WHERE id = " + userId'
        
        # Act
        warnings = checker.check_patterns(code, 'golang')
        
        # Assert
        assert len(warnings) > 0
        assert any('SQL' in w.category for w in warnings)
        assert any(w.severity == 'high' for w in warnings)
    
    def test_check_patterns_unsupported_language(self):
        """Test that unsupported languages return empty warnings."""
        # Arrange
        checker = SecurityPatternChecker()
        code = "some code"
        
        # Act
        warnings = checker.check_patterns(code, 'rust')
        
        # Assert
        assert warnings == []
    
    def test_get_supported_languages(self):
        """Test that get_supported_languages returns expected languages."""
        # Arrange
        checker = SecurityPatternChecker()
        
        # Act
        languages = checker.get_supported_languages()
        
        # Assert
        assert 'python' in languages
        assert 'bash' in languages
        assert 'golang' in languages
        assert 'go' in languages


class TestSecurityPatternCheckerInitialization:
    """Tests for SecurityPatternChecker initialization."""
    
    def test_initialization_with_sast_runners(self):
        """Test that SAST runners are initialized correctly."""
        # Act
        with patch('src.security.sast_runners.BanditRunner'), \
             patch('src.security.sast_runners.GoSecRunner'), \
             patch('src.security.sast_runners.ShellCheckRunner'):
            checker = SecurityPatternChecker()
        
        # Assert
        assert hasattr(checker, 'sast_runners')
        assert 'python' in checker.sast_runners
        assert 'golang' in checker.sast_runners
        assert 'go' in checker.sast_runners
        assert 'bash' in checker.sast_runners
        assert 'shell' in checker.sast_runners
    
    def test_initialization_without_sast_runners_fallback(self, caplog):
        """Test graceful fallback when SAST runners cannot be initialized."""
        # Arrange
        with patch('src.security.sast_runners.BanditRunner', side_effect=ImportError("Module not found")):
            # Act
            with caplog.at_level(logging.WARNING):
                checker = SecurityPatternChecker()
            
            # Assert
            assert checker.sast_runners == {}
            assert any('Failed to initialize SAST runners' in record.message for record in caplog.records)
