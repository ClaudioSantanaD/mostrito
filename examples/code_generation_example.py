"""
Example of using the refactored inference module for code generation.

This demonstrates the new architecture with separated responsibilities.
"""

import asyncio
from src.inference import (
    OllamaClient,
    CodeGenerator,
    PromptBuilder,
    CodeValidator,
    OllamaConfig
)


async def main():
    """Demonstrate code generation with the refactored architecture."""
    
    # 1. Setup components
    print("Setting up components...")
    config = OllamaConfig(
        base_url="http://localhost:11434",
        available_models=["redsage-qwen3-8b"]
    )
    
    ollama_client = OllamaClient(config)
    prompt_builder = PromptBuilder()
    code_validator = CodeValidator()
    
    code_generator = CodeGenerator(
        ollama_client=ollama_client,
        prompt_builder=prompt_builder,
        code_validator=code_validator
    )
    
    # 2. Check Ollama connection
    print("\nChecking Ollama connection...")
    if not await ollama_client.check_connection():
        print("❌ Ollama is not running. Please start Ollama first.")
        return
    print("✅ Ollama is running")
    
    # 3. Generate code with GENERAL domain
    print("\n" + "="*60)
    print("EXAMPLE 1: General Python Code")
    print("="*60)
    
    result1 = await code_generator.generate_code(
        task_description="Create a function to calculate fibonacci numbers",
        language="python",
        domain="general"
    )
    
    print(f"\nGenerated Code ({result1.generation_time_ms:.0f}ms):")
    print("-" * 60)
    print(result1.code)
    print("-" * 60)
    print(f"Syntax Valid: {result1.syntax_valid}")
    print(f"Has Comments: {result1.has_comments}")
    if result1.syntax_errors:
        print(f"Syntax Errors: {result1.syntax_errors}")
    if result1.warnings:
        print(f"Warnings: {result1.warnings}")
    
    # 4. Generate code with CYBERSECURITY domain
    print("\n" + "="*60)
    print("EXAMPLE 2: Cybersecurity Python Code")
    print("="*60)
    
    result2 = await code_generator.generate_code(
        task_description="Create a function to validate user input for SQL queries",
        language="python",
        domain="cybersecurity"  # ← Uses specialized security prompt
    )
    
    print(f"\nGenerated Code ({result2.generation_time_ms:.0f}ms):")
    print("-" * 60)
    print(result2.code)
    print("-" * 60)
    print(f"Syntax Valid: {result2.syntax_valid}")
    print(f"Has Comments: {result2.has_comments}")
    print(f"Metadata: {result2.metadata}")
    
    # 5. Generate code with NETWORKING domain
    print("\n" + "="*60)
    print("EXAMPLE 3: Networking Bash Script")
    print("="*60)
    
    result3 = await code_generator.generate_code(
        task_description="Create a script to check if a port is open",
        language="bash",
        domain="networking"  # ← Uses specialized networking prompt
    )
    
    print(f"\nGenerated Code ({result3.generation_time_ms:.0f}ms):")
    print("-" * 60)
    print(result3.code)
    print("-" * 60)
    print(f"Syntax Valid: {result3.syntax_valid}")
    print(f"Has Comments: {result3.has_comments}")
    
    # 6. Demonstrate validation independently
    print("\n" + "="*60)
    print("EXAMPLE 4: Independent Code Validation")
    print("="*60)
    
    test_code = """
def hello():
    print("Hello, World!")
    return True
"""
    
    validation = code_validator.validate(test_code, "python")
    print(f"\nValidating code:")
    print(test_code)
    print(f"Valid: {validation.valid}")
    print(f"Errors: {validation.errors}")
    print(f"Has Comments: {code_validator.has_comments(test_code, 'python')}")
    
    # 7. Demonstrate prompt building independently
    print("\n" + "="*60)
    print("EXAMPLE 5: Independent Prompt Building")
    print("="*60)
    
    prompt = prompt_builder.build_code_prompt(
        task_description="Create a secure authentication function",
        language="python",
        domain="cybersecurity"
    )
    
    print("\nGenerated Prompt:")
    print("-" * 60)
    print(prompt[:500] + "..." if len(prompt) > 500 else prompt)
    print("-" * 60)
    
    # 8. Show available domains and languages
    print("\n" + "="*60)
    print("AVAILABLE CONFIGURATIONS")
    print("="*60)
    
    print(f"\nAvailable Domains: {prompt_builder.get_available_domains()}")
    print(f"Languages for 'cybersecurity': {prompt_builder.get_available_languages('cybersecurity')}")
    print(f"Languages for 'networking': {prompt_builder.get_available_languages('networking')}")
    print(f"Languages for 'general': {prompt_builder.get_available_languages('general')}")
    
    print("\n✅ All examples completed successfully!")


if __name__ == "__main__":
    asyncio.run(main())
