"""
Unit tests for SAST Runners infrastructure.

Tests cover:
- JSON output parsing for Bandit, GoSec, ShellCheck
- Tool installation checking
- Timeout handling
- Temporary file cleanup
- Error handling
"""

import json
import pytest
from unittest.mock import Mock, patch, MagicMock
import subprocess
import os

from src.security.sast_runners import (
    SASTRunner,
    SASTToolConfig,
    SASTToolNotInstalledError,
    BanditRunner,
    GoSecRunner,
    ShellCheckRunner,
    check_all_tools,
)
from src.security.pattern_checker import SecurityWarning


class TestBanditRunner:
    """Tests for BanditRunner."""
    
    def test_get_tool_name(self):
        """Test BanditRunner returns correct tool name."""
        with patch('shutil.which', return_value='/usr/bin/bandit'):
            runner = BanditRunner()
            assert runner.tool_name == "bandit"
    
    def test_get_installation_command(self):
        """Test BanditRunner returns correct installation command."""
        with patch('shutil.which', return_value='/usr/bin/bandit'):
            runner = BanditRunner()
            assert "pip install bandit" in runner._get_installation_command()
    
    def test_build_command(self):
        """Test BanditRunner builds correct command."""
        with patch('shutil.which', return_value='/usr/bin/bandit'):
            runner = BanditRunner()
            command = runner._build_command('/tmp/test.py', 'python')
            assert command == ["bandit", "-f", "json", "-r", "/tmp/test.py"]
    
    def test_parse_output_valid_json(self):
        """Test BanditRunner parses valid JSON output correctly."""
        with patch('shutil.which', return_value='/usr/bin/bandit'):
            runner = BanditRunner()
            
            # Mock Bandit JSON output
            bandit_output = {
                "results": [
                    {
                        "issue_severity": "HIGH",
                        "issue_confidence": "HIGH",
                        "issue_text": "Use of exec detected.",
                        "line_number": 10,
                        "test_id": "B102",
                        "test_name": "exec_used"
                    },
                    {
                        "issue_severity": "MEDIUM",
                        "issue_confidence": "MEDIUM",
                        "issue_text": "Consider possible security implications.",
                        "line_number": 15,
                        "test_id": "B201",
                        "test_name": "flask_debug_true"
                    }
                ]
            }
            
            stdout = json.dumps(bandit_output)
            warnings = runner._parse_output(stdout, "", "python")
            
            assert len(warnings) == 2
            assert warnings[0].severity == "high"
            assert warnings[0].category == "Exec Used"
            assert "B102" in warnings[0].message
            assert warnings[0].line_number == 10
            assert warnings[0].tool == "bandit"
            
            assert warnings[1].severity == "medium"
            assert warnings[1].line_number == 15
    
    def test_parse_output_empty_results(self):
        """Test BanditRunner handles empty results."""
        with patch('shutil.which', return_value='/usr/bin/bandit'):
            runner = BanditRunner()
            
            bandit_output = {"results": []}
            stdout = json.dumps(bandit_output)
            warnings = runner._parse_output(stdout, "", "python")
            
            assert len(warnings) == 0
    
    def test_parse_output_malformed_json(self):
        """Test BanditRunner handles malformed JSON gracefully."""
        with patch('shutil.which', return_value='/usr/bin/bandit'):
            runner = BanditRunner()
            
            stdout = "This is not valid JSON"
            warnings = runner._parse_output(stdout, "", "python")
            
            assert len(warnings) == 0
    
    def test_map_severity(self):
        """Test BanditRunner severity mapping."""
        with patch('shutil.which', return_value='/usr/bin/bandit'):
            runner = BanditRunner()
            
            assert runner._map_severity("HIGH") == "high"
            assert runner._map_severity("MEDIUM") == "medium"
            assert runner._map_severity("LOW") == "low"
            assert runner._map_severity("UNKNOWN") == "medium"  # default


class TestGoSecRunner:
    """Tests for GoSecRunner."""
    
    def test_get_tool_name(self):
        """Test GoSecRunner returns correct tool name."""
        with patch('shutil.which', return_value='/usr/bin/gosec'):
            runner = GoSecRunner()
            assert runner.tool_name == "gosec"
    
    def test_build_command(self):
        """Test GoSecRunner builds correct command."""
        with patch('shutil.which', return_value='/usr/bin/gosec'):
            runner = GoSecRunner()
            command = runner._build_command('/tmp/test.go', 'golang')
            assert command == ["gosec", "-fmt=json", "/tmp/test.go"]
    
    def test_parse_output_valid_json(self):
        """Test GoSecRunner parses valid JSON output correctly."""
        with patch('shutil.which', return_value='/usr/bin/gosec'):
            runner = GoSecRunner()
            
            # Mock GoSec JSON output
            gosec_output = {
                "Issues": [
                    {
                        "severity": "HIGH",
                        "confidence": "HIGH",
                        "details": "SQL string concatenation",
                        "line": "15",
                        "column": "10",
                        "rule_id": "G201"
                    },
                    {
                        "severity": "MEDIUM",
                        "confidence": "MEDIUM",
                        "details": "Subprocess launched with variable",
                        "line": "25",
                        "rule_id": "G204"
                    }
                ]
            }
            
            stdout = json.dumps(gosec_output)
            warnings = runner._parse_output(stdout, "", "golang")
            
            assert len(warnings) == 2
            assert warnings[0].severity == "high"
            assert warnings[0].category == "G201"
            assert "G201" in warnings[0].message
            assert warnings[0].line_number == 15
            assert warnings[0].tool == "gosec"
            
            assert warnings[1].severity == "medium"
            assert warnings[1].line_number == 25
    
    def test_parse_output_empty_issues(self):
        """Test GoSecRunner handles empty issues."""
        with patch('shutil.which', return_value='/usr/bin/gosec'):
            runner = GoSecRunner()
            
            gosec_output = {"Issues": []}
            stdout = json.dumps(gosec_output)
            warnings = runner._parse_output(stdout, "", "golang")
            
            assert len(warnings) == 0
    
    def test_map_severity(self):
        """Test GoSecRunner severity mapping."""
        with patch('shutil.which', return_value='/usr/bin/gosec'):
            runner = GoSecRunner()
            
            assert runner._map_severity("HIGH") == "high"
            assert runner._map_severity("MEDIUM") == "medium"
            assert runner._map_severity("LOW") == "low"


class TestShellCheckRunner:
    """Tests for ShellCheckRunner."""
    
    def test_get_tool_name(self):
        """Test ShellCheckRunner returns correct tool name."""
        with patch('shutil.which', return_value='/usr/bin/shellcheck'):
            runner = ShellCheckRunner()
            assert runner.tool_name == "shellcheck"
    
    def test_build_command(self):
        """Test ShellCheckRunner builds correct command."""
        with patch('shutil.which', return_value='/usr/bin/shellcheck'):
            runner = ShellCheckRunner()
            command = runner._build_command('/tmp/test.sh', 'bash')
            assert command == ["shellcheck", "-f", "json", "/tmp/test.sh"]
    
    def test_parse_output_valid_json(self):
        """Test ShellCheckRunner parses valid JSON output correctly."""
        with patch('shutil.which', return_value='/usr/bin/shellcheck'):
            runner = ShellCheckRunner()
            
            # Mock ShellCheck JSON output
            shellcheck_output = [
                {
                    "level": "error",
                    "message": "Double quote to prevent globbing",
                    "line": 5,
                    "column": 10,
                    "code": 2086
                },
                {
                    "level": "warning",
                    "message": "Use $(...) instead of legacy backtick syntax",
                    "line": 8,
                    "code": 2006
                }
            ]
            
            stdout = json.dumps(shellcheck_output)
            warnings = runner._parse_output(stdout, "", "bash")
            
            assert len(warnings) == 2
            assert warnings[0].severity == "high"  # error -> high
            assert warnings[0].category == "SC2086"
            assert "SC2086" in warnings[0].message
            assert warnings[0].line_number == 5
            assert warnings[0].tool == "shellcheck"
            
            assert warnings[1].severity == "medium"  # warning -> medium
            assert warnings[1].line_number == 8
    
    def test_parse_output_empty_list(self):
        """Test ShellCheckRunner handles empty list."""
        with patch('shutil.which', return_value='/usr/bin/shellcheck'):
            runner = ShellCheckRunner()
            
            stdout = json.dumps([])
            warnings = runner._parse_output(stdout, "", "bash")
            
            assert len(warnings) == 0
    
    def test_map_severity(self):
        """Test ShellCheckRunner severity mapping."""
        with patch('shutil.which', return_value='/usr/bin/shellcheck'):
            runner = ShellCheckRunner()
            
            assert runner._map_severity("error") == "high"
            assert runner._map_severity("warning") == "medium"
            assert runner._map_severity("info") == "low"
            assert runner._map_severity("style") == "low"


class TestSASTRunnerBase:
    """Tests for SASTRunner base class functionality."""
    
    def test_check_installation_tool_found(self):
        """Test _check_installation succeeds when tool is found."""
        with patch('src.security.sast_runners.shutil.which', return_value='/usr/bin/bandit'):
            runner = BanditRunner()
            # _check_installation() was already called in __init__, so just verify it worked
            assert runner.config.tool_path == '/usr/bin/bandit'
    
    def test_check_installation_tool_not_found(self):
        """Test _check_installation raises error when tool not found."""
        with patch('shutil.which', return_value=None):
            with pytest.raises(SASTToolNotInstalledError) as exc_info:
                BanditRunner()
            
            assert "bandit" in str(exc_info.value)
            assert "pip install bandit" in str(exc_info.value)
    
    @patch('subprocess.run')
    @patch('tempfile.mkstemp')
    @patch('os.fdopen')
    @patch('os.unlink')
    @patch('os.path.exists')
    def test_run_analysis_success(self, mock_exists, mock_unlink, mock_fdopen, mock_mkstemp, mock_run):
        """Test successful run_analysis execution."""
        with patch('shutil.which', return_value='/usr/bin/bandit'):
            # Setup mocks
            mock_mkstemp.return_value = (3, '/tmp/test.py')
            mock_file = MagicMock()
            mock_fdopen.return_value.__enter__.return_value = mock_file
            mock_exists.return_value = True  # Ensure temp file exists check passes
            
            bandit_output = {"results": [
                {
                    "issue_severity": "HIGH",
                    "issue_text": "Use of exec",
                    "line_number": 10,
                    "test_id": "B102",
                    "test_name": "exec_used"
                }
            ]}
            
            mock_run.return_value = Mock(
                returncode=0,
                stdout=json.dumps(bandit_output),
                stderr=""
            )
            
            runner = BanditRunner()
            warnings = runner.run_analysis("exec('malicious')", "python")
            
            # Verify temp file was created and cleaned up
            assert mock_mkstemp.called
            assert mock_unlink.called
            
            # Verify subprocess was called
            assert mock_run.called
            call_args = mock_run.call_args[0][0]
            assert call_args[0] == "bandit"
            
            # Verify warnings were parsed
            assert len(warnings) == 1
            assert warnings[0].severity == "high"
    
    @patch('subprocess.run')
    @patch('tempfile.mkstemp')
    @patch('os.fdopen')
    @patch('os.unlink')
    @patch('os.path.exists')
    def test_run_analysis_timeout(self, mock_exists, mock_unlink, mock_fdopen, mock_mkstemp, mock_run):
        """Test run_analysis handles timeout."""
        with patch('shutil.which', return_value='/usr/bin/bandit'):
            # Setup mocks
            mock_mkstemp.return_value = (3, '/tmp/test.py')
            mock_file = MagicMock()
            mock_fdopen.return_value.__enter__.return_value = mock_file
            mock_exists.return_value = True  # Ensure temp file exists check passes
            
            mock_run.side_effect = subprocess.TimeoutExpired(
                cmd=['bandit'], timeout=30
            )
            
            runner = BanditRunner()
            
            with pytest.raises(subprocess.TimeoutExpired):
                runner.run_analysis("exec('malicious')", "python")
            
            # Verify temp file cleanup still happens
            assert mock_unlink.called
    
    @patch('tempfile.mkstemp')
    @patch('os.fdopen')
    @patch('os.unlink')
    @patch('os.path.exists')
    def test_temp_file_cleanup_on_error(self, mock_exists, mock_unlink, mock_fdopen, mock_mkstemp):
        """Test temp file is cleaned up even when errors occur."""
        with patch('shutil.which', return_value='/usr/bin/bandit'):
            # Setup mocks
            mock_mkstemp.return_value = (3, '/tmp/test.py')
            mock_exists.return_value = True
            
            # Make subprocess.run raise an exception
            with patch('subprocess.run', side_effect=Exception("Tool crashed")):
                runner = BanditRunner()
                
                with pytest.raises(Exception):
                    runner.run_analysis("code", "python")
                
                # Verify cleanup was attempted
                assert mock_unlink.called
    
    def test_get_file_suffix(self):
        """Test _get_file_suffix returns correct suffixes."""
        with patch('shutil.which', return_value='/usr/bin/bandit'):
            runner = BanditRunner()
            
            assert runner._get_file_suffix('python') == '.py'
            assert runner._get_file_suffix('golang') == '.go'
            assert runner._get_file_suffix('go') == '.go'
            assert runner._get_file_suffix('bash') == '.sh'
            assert runner._get_file_suffix('shell') == '.sh'
            assert runner._get_file_suffix('unknown') == '.txt'


class TestSASTToolNotInstalledError:
    """Tests for SASTToolNotInstalledError exception."""
    
    def test_exception_message(self):
        """Test exception message contains tool name and install command."""
        error = SASTToolNotInstalledError("bandit", "pip install bandit")
        
        assert "bandit" in str(error)
        assert "pip install bandit" in str(error)
        assert error.tool_name == "bandit"
        assert error.installation_cmd == "pip install bandit"


class TestCheckAllTools:
    """Tests for check_all_tools utility function."""
    
    @patch('shutil.which')
    def test_check_all_tools_all_installed(self, mock_which):
        """Test check_all_tools when all tools are installed."""
        mock_which.return_value = '/usr/bin/tool'
        
        status = check_all_tools()
        
        assert status['bandit'] == 'installed'
        assert status['gosec'] == 'installed'
        assert status['shellcheck'] == 'installed'
    
    @patch('shutil.which')
    def test_check_all_tools_none_installed(self, mock_which):
        """Test check_all_tools when no tools are installed."""
        mock_which.return_value = None
        
        status = check_all_tools()
        
        assert status['bandit'] == 'not installed'
        assert status['gosec'] == 'not installed'
        assert status['shellcheck'] == 'not installed'
    
    @patch('shutil.which')
    def test_check_all_tools_partial_installation(self, mock_which):
        """Test check_all_tools with partial installation."""
        def which_side_effect(tool):
            if tool == 'bandit':
                return '/usr/bin/bandit'
            return None
        
        mock_which.side_effect = which_side_effect
        
        status = check_all_tools()
        
        assert status['bandit'] == 'installed'
        assert status['gosec'] == 'not installed'
        assert status['shellcheck'] == 'not installed'


class TestSASTToolConfig:
    """Tests for SASTToolConfig dataclass."""
    
    def test_default_config(self):
        """Test SASTToolConfig default values."""
        config = SASTToolConfig()
        
        assert config.tool_path is None
        assert config.timeout == 30
        assert config.max_output_size == 10 * 1024 * 1024
    
    def test_custom_config(self):
        """Test SASTToolConfig with custom values."""
        config = SASTToolConfig(
            tool_path='/custom/path/bandit',
            timeout=60,
            max_output_size=1024
        )
        
        assert config.tool_path == '/custom/path/bandit'
        assert config.timeout == 60
        assert config.max_output_size == 1024
