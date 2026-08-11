"""
Prompt builder for code generation.

Constructs specialized prompts based on domain, language, and context.
"""

import logging
from pathlib import Path
from typing import Dict, Optional
import yaml

logger = logging.getLogger(__name__)


class PromptBuilder:
    """
    Builds specialized prompts for code generation.
    
    Loads templates from YAML configuration and constructs
    domain-specific, language-specific prompts.
    """
    
    def __init__(self, templates_path: Optional[Path] = None):
        """
        Initialize prompt builder.
        
        Args:
            templates_path: Path to YAML templates file
                           (defaults to prompt_templates.yaml in same directory)
        """
        if templates_path is None:
            templates_path = Path(__file__).parent / "prompt_templates.yaml"
        
        self.templates_path = templates_path
        self.templates = self._load_templates()
        
        logger.info(f"PromptBuilder initialized with {len(self.templates)} domains")
    
    def _load_templates(self) -> Dict[str, Dict[str, str]]:
        """
        Load prompt templates from YAML file.
        
        Returns:
            Dictionary of {domain: {language: template}}
        """
        try:
            with open(self.templates_path, 'r', encoding='utf-8') as f:
                templates = yaml.safe_load(f)
            
            logger.info(f"Loaded templates from {self.templates_path}")
            return templates
        
        except FileNotFoundError:
            logger.error(f"Templates file not found: {self.templates_path}")
            return self._get_fallback_templates()
        
        except yaml.YAMLError as e:
            logger.error(f"Error parsing templates YAML: {e}")
            return self._get_fallback_templates()
    
    def _get_fallback_templates(self) -> Dict[str, Dict[str, str]]:
        """
        Get fallback templates if YAML loading fails.
        
        Returns:
            Basic hardcoded templates
        """
        return {
            "general": {
                "python": "Generate Python code for: {task_description}\n\nCode:",
                "golang": "Generate Go code for: {task_description}\n\nCode:",
                "bash": "Generate Bash script for: {task_description}\n\nCode:"
            }
        }
    
    def build_code_prompt(
        self,
        task_description: str,
        language: str,
        domain: str = "general",
        additional_context: Optional[str] = None
    ) -> str:
        """
        Build specialized code generation prompt.
        
        Args:
            task_description: Description of the coding task
            language: Programming language (python, golang, bash)
            domain: Technical domain (cybersecurity, networking, general)
            additional_context: Optional additional context to include
            
        Returns:
            Formatted prompt string
            
        Example:
            >>> builder.build_code_prompt(
            ...     "Create a function to scan ports",
            ...     language="python",
            ...     domain="cybersecurity"
            ... )
        """
        # Normalize inputs
        language = language.lower()
        domain = domain.lower()
        
        # Get template for domain and language
        template = self._get_template(domain, language)
        
        # Format template with task description
        try:
            prompt = template.format(task_description=task_description, language=language)
        except KeyError as e:
            logger.warning(f"Template formatting error: {e}, using simple format")
            prompt = f"{template}\n\nTask: {task_description}"
        
        # Add additional context if provided
        if additional_context:
            prompt = f"{prompt}\n\nAdditional Context:\n{additional_context}"
        
        return prompt
    
    def _get_template(self, domain: str, language: str) -> str:
        """
        Get template for specific domain and language.
        
        Falls back to general domain if specific domain not found.
        Falls back to Python if specific language not found.
        
        Args:
            domain: Technical domain
            language: Programming language
            
        Returns:
            Template string
        """
        # Try exact match
        if domain in self.templates and language in self.templates[domain]:
            return self.templates[domain][language]
        
        # Fallback to general domain
        if language in self.templates.get("general", {}):
            logger.debug(f"Using general template for {language} (domain '{domain}' not found)")
            return self.templates["general"][language]
        
        # Fallback to Python in general domain
        if "python" in self.templates.get("general", {}):
            logger.warning(
                f"Template not found for domain='{domain}', language='{language}'. "
                f"Using general Python template"
            )
            return self.templates["general"]["python"]
        
        # Ultimate fallback
        logger.error("No templates available, using minimal fallback")
        return "Generate {language} code for: {task_description}"
    
    def get_available_domains(self) -> list[str]:
        """
        Get list of available domains.
        
        Returns:
            List of domain names
        """
        return list(self.templates.keys())
    
    def get_available_languages(self, domain: str = "general") -> list[str]:
        """
        Get list of available languages for a domain.
        
        Args:
            domain: Technical domain
            
        Returns:
            List of language names
        """
        return list(self.templates.get(domain, {}).keys())
    
    def supports_domain(self, domain: str) -> bool:
        """
        Check if domain is supported.
        
        Args:
            domain: Technical domain
            
        Returns:
            True if domain has templates
        """
        return domain.lower() in self.templates
    
    def supports_language(self, language: str, domain: str = "general") -> bool:
        """
        Check if language is supported for domain.
        
        Args:
            language: Programming language
            domain: Technical domain
            
        Returns:
            True if language has template for domain
        """
        return language.lower() in self.templates.get(domain.lower(), {})
    
    def reload_templates(self):
        """
        Reload templates from file.
        
        Useful for hot-reloading configuration changes.
        """
        logger.info("Reloading prompt templates")
        self.templates = self._load_templates()
