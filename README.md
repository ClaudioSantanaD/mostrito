# Cybersecurity Chatbot with Multi-Model Architecture

A specialized local chatbot for cybersecurity, Golang, networking, Python, and Bash assistance using hierarchical reasoning (HRM) and multi-model architecture.

## Features

- **Multi-Model Architecture**: Domain-specific LLM models (RedSage-Qwen3-8B for cybersecurity, Llama-3.1 for Golang/Networks)
- **Domain-Aware Routing**: Automatic detection and routing to specialized models
- **RAG Integration**: Retrieval-Augmented Generation with ChromaDB/Qdrant
- **HuggingFace Datasets**: ~107K curated examples across all domains
- **Vulnerability Scanner**: Automatic code security analysis with SecureBERT2.0
- **Hierarchical Reasoning**: HRM-based task decomposition and orchestration
- **100% Local Execution**: No external API calls, runs on 32GB RAM

## Architecture

### Specialized Models

#### LLM Models
- **RedSage-Qwen3-8B** (Cybersecurity, Python, Bash) - Primary model
- **Llama-3.1-8B-Golang-Coder** (Golang)
- **Llama-3.1-8B-Computer-Networks** (Networking)

#### Embedding Models
- **SecureBERT2.0** (Cybersecurity)
- **Qwen2.5-Coder-Shell** (Bash/Shell)
- **nomic-embed-text** (General)

### System Components

1. **Domain-Aware Model Router**: Detects query domain and selects appropriate model
2. **Model Manager**: Dynamic loading/unloading to stay within 32GB RAM
3. **RAG Module**: Multi-domain document retrieval with specialized embeddings
4. **HRM Agent**: Hierarchical task decomposition and orchestration
5. **Vulnerability Scanner**: Code security analysis
6. **Memory System**: Conversation history and solution tracking

## Project Structure

```
.
├── config/
│   └── config.yaml              # Main configuration file
├── src/
│   ├── config/                  # Configuration management
│   │   ├── __init__.py
│   │   ├── models.py           # Pydantic configuration models
│   │   └── manager.py          # Configuration loader
│   └── __init__.py
├── data/                        # Data storage (vector DB, memory, datasets)
├── docs/                        # Documentation by domain
├── tests/                       # Test suite
├── logs/                        # Application logs
├── pyproject.toml              # Project dependencies
└── README.md
```

## Installation

### Prerequisites

- Python 3.10 or higher
- 32GB RAM recommended
- Ollama installed and running

### Install Ollama

```bash
# Linux/macOS
curl -fsSL https://ollama.com/install.sh | sh

# Windows
# Download from https://ollama.com/download
```

### Create Virtual Environment and Install Dependencies

```bash
# Crear entorno virtual
python -m venv venv

# Activar entorno virtual
# En Windows:
venv\Scripts\activate
# En Linux/macOS:
source venv/bin/activate

# Instalar dependencias
pip install -r requirements.txt
```

### Download Models

```bash
# Primary cybersecurity model
ollama pull redsage-qwen3-8b-q8_0

# Golang model
ollama pull llama-3.1-8b-golang-coder-q8_0

# Networking model
ollama pull llama-3.1-8b-computer-networks-q8_0
```

## Configuration

The main configuration file is `config/config.yaml`. Key sections:

### Models Configuration

```yaml
models:
  llm:
    cybersecurity:
      primary: redsage-qwen3-8b-q8_0
      specialization: "Threat analysis, vulnerability management"
    golang:
      primary: llama-3.1-8b-golang-coder-q8_0
    # ... other domains
```

### Domain Router

```yaml
domain_router:
  confidence_threshold: 0.6
  multi_domain_strategy: "decompose"
  domain_keywords:
    cybersecurity: ["vulnerability", "exploit", "security"]
    # ... other domains
```

### Resource Limits

```yaml
model_management:
  max_ram_gb: 28
  model_idle_timeout_minutes: 5
  enable_dynamic_loading: true

resources:
  max_ram_gb: 28
  enable_memory_monitoring: true
```

### Generation Parameters

```yaml
ollama:
  generation:
    temperature: 0.7
    top_p: 0.9
    max_tokens: 4096
    num_ctx: 8192
```

## Usage

### Basic Usage

```bash
# Start the chatbot
python -m src.main

# Or using the installed script
chatbot
```

### Configuration Validation

```bash
# Activar entorno virtual primero
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate

# Validar configuración
python .kiro/kiro-utils/validate_config.py
```

## Development

### Running Tests

```bash
# Activar entorno virtual primero
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate

# Instalar dependencias de desarrollo
pip install pytest pytest-asyncio pytest-cov

# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_config.py
```

### Code Formatting

```bash
# Format code
black src/ tests/

# Sort imports
isort src/ tests/

# Lint
flake8 src/ tests/
```

## HuggingFace Datasets

The system integrates ~107K examples from curated datasets:

### Cybersecurity (~58K)
- MITRE ATT&CK + CVEs + ExploitDB
- Cybersecurity Q&A and incident response
- Kali Linux pentesting commands
- Vulnerability patches

### Golang (~22K)
- Golang code examples and best practices
- Q&A on frameworks and patterns

### Python (~10K)
- Python security code patterns

### Bash (~7K)
- Shell commands and scripting
- Natural language to shell translation

### Networking (~10K)
- Network commands and configuration
- Protocol troubleshooting

## Requirements

Key requirements addressed:

- **Req 1**: Local inference with Ollama (Qwen2.5-Coder, DeepSeek-Coder-V2)
- **Req 2**: PDF/HTML document processing
- **Req 3**: Local vector database (ChromaDB/Qdrant)
- **Req 4**: HRM-based hierarchical reasoning
- **Req 5**: RAG with semantic search
- **Req 6**: Hierarchical memory system
- **Req 7**: Multi-domain specialization
- **Req 8**: Code generation with verification
- **Req 9**: Conversational CLI interface
- **Req 10**: Resource optimization (32GB RAM)
- **Req 11**: YAML/JSON configuration
- **Req 12**: Error handling and recovery

## License

MIT License

## Contributing

Contributions are welcome! Please ensure:

1. All tests pass
2. Code is formatted with black
3. Type hints are included
4. Documentation is updated

## Acknowledgments

- HRM architecture inspiration
- RedSage-Qwen3-8B by RISys-Lab
- SecureBERT2.0 by Cisco AI
- Ollama for local LLM execution
- LangChain for orchestration
