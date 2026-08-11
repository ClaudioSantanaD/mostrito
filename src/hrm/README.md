# HRM (Hierarchical Reasoning Module)

Este módulo implementa la orquestación de tareas con razonamiento jerárquico, incluyendo el componente crítico **HRMTaskExecutor** que resuelve el anti-patrón de inversión RAG-LLM.

## Componentes

### HRMTaskExecutor

Orquestador principal que ejecuta subtareas siguiendo el flujo correcto RAG-LLM.

#### Problema que Resuelve

**Anti-patrón de Inversión RAG-LLM**: Cargar el LLM (~8.5GB) ANTES de tener el contexto RAG, bloqueando RAM/VRAM durante I/O de ChromaDB.

**Solución**: Cargar el LLM solo DESPUÉS de:
1. Seleccionar modelo
2. Ejecutar búsqueda RAG
3. Ensamblar prompt final con contexto

#### Flujo de Ejecución (7 Pasos)

```python
# Flujo correcto implementado por HRMTaskExecutor.execute_subtask()

1. Domain Router: Seleccionar NOMBRES de modelos (LLM + embeddings)
   ↓
2. RAG Orchestrator: Cargar embeddings → Buscar → Descargar embeddings
   ↓
3. Prompt Builder: Ensamblar prompt = Template + Query + Contexto RAG
   ↓
4. Model Manager: Cargar LLM (~8.5GB) ← SOLO AHORA
   ↓
5. Ollama Client: Generar respuesta con prompt completo
   ↓
6. Vulnerability Scanner: Validar código (si aplica)
   ↓
7. Retornar SubtaskResult con métricas
```

#### Uso Básico

```python
from src.hrm import HRMTaskExecutor, TaskExecutorConfig
from src.routing.domain_router import DomainAwareModelRouter
from src.rag.orchestrator import RAGOrchestrator
from src.inference.prompt_builder import PromptBuilder
from src.resource.model_manager import ModelManager
from src.inference.ollama_client import OllamaClient
from src.security.vulnerability_scanner import VulnerabilityScanner

# Configuración
config = TaskExecutorConfig(
    rag_top_k=5,
    use_reranking=True,
    prompt_template_type="conversational",
    temperature=0.7,
    max_tokens=2048
)

# Inicializar ejecutor con dependencias
executor = HRMTaskExecutor(
    domain_router=router,
    rag_orchestrator=rag,
    prompt_builder=builder,
    model_manager=manager,
    ollama_client=client,
    vuln_scanner=scanner,
    config=config
)

# Ejecutar subtarea
result = await executor.execute_subtask(
    query="¿Cómo escanear puertos con nmap en Python?",
    detected_domains=None  # Se detectará automáticamente
)

# Acceder a resultados
print(f"Respuesta: {result.response}")
print(f"Dominio: {result.domain}")
print(f"Modelo usado: {result.model_used}")
print(f"Fuentes: {len(result.sources)}")
print(f"Confianza: {result.confidence}")
print(f"Tiempo total: {result.execution_time_ms:.0f}ms")
print(f"  - RAG: {result.rag_retrieval_time_ms:.0f}ms")
print(f"  - Load: {result.llm_load_time_ms:.0f}ms")
print(f"  - Gen: {result.llm_generation_time_ms:.0f}ms")

if result.code_validation:
    print(f"Vulnerabilidades: {result.code_validation.has_vulnerabilities}")
```

#### Ejecución en Batch

```python
# Ejecutar múltiples subtareas secuencialmente
queries = [
    "Explicar qué es nmap",
    "Mostrar ejemplo de escaneo de puertos con Python",
    "Explicar cómo interpretar los resultados"
]

results = await executor.execute_batch(queries)

for i, result in enumerate(results, 1):
    print(f"\n=== Subtarea {i} ===")
    print(f"Query: {result.query}")
    print(f"Modelo: {result.model_used}")
    print(f"Tiempo: {result.execution_time_ms:.0f}ms")
```

#### Integración con HRM Agent

```python
class HRMConversationalAgent:
    def __init__(self, task_executor: HRMTaskExecutor, ...):
        self.task_executor = task_executor
        # ... otros componentes
    
    async def execute_subtask(
        self,
        subtask: Subtask,
        context: ConversationContext
    ) -> SubtaskResult:
        """Delega ejecución a HRMTaskExecutor."""
        result = await self.task_executor.execute_subtask(
            query=subtask.description,
            detected_domains=self.current_domains,
            conversation_context=context
        )
        return result
```

## Dataclasses

### SubtaskResult

```python
@dataclass
class SubtaskResult:
    query: str                      # Consulta ejecutada
    response: str                   # Respuesta generada
    domain: str                     # Dominio detectado
    model_used: str                 # Modelo LLM usado
    sources: List[RAGSource]        # Fuentes RAG
    confidence: float               # Confianza (0.0-1.0)
    code_validation: Optional[CodeValidation]  # Validación de código
    execution_time_ms: float        # Tiempo total
    rag_retrieval_time_ms: float    # Tiempo RAG
    llm_load_time_ms: float         # Tiempo carga LLM
    llm_generation_time_ms: float   # Tiempo generación
```

### CodeValidation

```python
@dataclass
class CodeValidation:
    has_vulnerabilities: bool       # True si hay vulnerabilidades
    vulnerabilities: List           # Lista de warnings
    severity_level: str             # 'low', 'medium', 'high', 'critical'
```

### TaskExecutorConfig

```python
@dataclass
class TaskExecutorConfig:
    rag_top_k: int = 5                     # Chunks RAG a recuperar
    use_reranking: bool = True             # Usar reranking para cyber
    prompt_template_type: str = "conversational"  # Tipo de template
    temperature: float = 0.7               # Temperatura generación
    max_tokens: int = 2048                 # Máximo tokens
    scannable_languages: List[str] = [     # Lenguajes a validar
        'python', 'javascript', 'go', 
        'bash', 'java', 'c', 'cpp'
    ]
```

## Excepciones

- **ModelLoadError**: Error al cargar modelo LLM
- **RAGRetrievalError**: Error en búsqueda RAG
- **GenerationError**: Error en generación de respuesta

```python
try:
    result = await executor.execute_subtask(query)
except ModelLoadError as e:
    print(f"Failed to load LLM: {e}")
except RAGRetrievalError as e:
    print(f"Failed RAG retrieval: {e}")
except GenerationError as e:
    print(f"Failed to generate response: {e}")
```

## Logging

El componente genera logs detallados de cada paso:

```
[Step 1/7] Selecting models for query: ¿Cómo escanear puertos...
✓ Selected LLM: redsage-qwen3-8b, Embeddings: securebert2.0, Domain: cybersecurity
[Step 2/7] Retrieving RAG context from collection: cybersecurity_docs
✓ RAG retrieval completed in 245.32ms, found 5 sources
[Step 3/7] Building final prompt with RAG context
✓ Prompt assembled, length: 3847 chars
[Step 4/7] Loading LLM model: redsage-qwen3-8b
✓ Model loaded in 12543.21ms
[Step 5/7] Generating response with redsage-qwen3-8b
✓ Response generated in 8932.45ms
[Step 6/7] Validating code in response
✓ Code validation passed, no vulnerabilities found
[Step 7/7] ✓ Subtask completed in 21768.12ms (RAG: 245ms, Load: 12543ms, Gen: 8932ms)
```

## Métricas de Rendimiento

El componente proporciona métricas detalladas por fase:

| Fase | Tiempo Típico | Descripción |
|------|---------------|-------------|
| RAG Retrieval | 100-500ms | Búsqueda vectorial + reranking |
| LLM Load | 0-15000ms | Carga de modelo (0ms si cached) |
| Generation | 5000-20000ms | Generación de respuesta |
| Code Validation | 50-200ms | Escaneo de vulnerabilidades |

**Nota**: El LLM solo se carga si no está en cache, de lo contrario Load Time ≈ 0ms.

## Beneficios vs Anti-Patrón

| Aspecto | Anti-Patrón (Antes) | HRMTaskExecutor (Ahora) |
|---------|---------------------|-------------------------|
| **RAM bloqueada** | 8.5GB durante RAG I/O | Solo 600MB durante RAG |
| **Orden** | LLM → RAG → Prompt | RAG → Prompt → LLM |
| **Tiempo bloqueo** | LLM ocioso esperando RAG | LLM cargado listo para generar |
| **Eficiencia** | Recursos desperdiciados | Recursos usados óptimamente |
| **Prompt** | Incompleto (sin contexto) | Completo antes de cargar LLM |

## Tests (Futuros)

```python
# Ejemplo de test unitario
async def test_execute_subtask_cyber_query():
    executor = HRMTaskExecutor(...)
    
    result = await executor.execute_subtask(
        query="Mostrar un ataque SQL injection en Python",
        detected_domains=None
    )
    
    assert result.domain == "cybersecurity"
    assert result.model_used == "redsage-qwen3-8b"
    assert len(result.sources) > 0
    assert result.code_validation is not None
    assert result.code_validation.has_vulnerabilities == True
```

## Referencias

- **Design Document**: `.kiro/specs/cybersecurity-chatbot-hrm/design.md` - Sección "0. HRM Task Executor"
- **Tasks**: `.kiro/specs/cybersecurity-chatbot-hrm/tasks.md` - Tarea 11.1
- **Requirements**: Requirements 4.1-4.6, 7.1-7.3, 8.2
