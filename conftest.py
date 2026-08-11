"""
Pytest configuration file for the project.

This file ensures that the src module is importable during tests
by adding the project root to sys.path.
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
