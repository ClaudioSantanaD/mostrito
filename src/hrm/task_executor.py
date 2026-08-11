"""
HRM Task Executor - Componente crítico para orquestación correcta RAG-LLM.

Este módulo implementa el flujo correcto para evitar el anti-patrón de inversión RAG-LLM:
1. Seleccionar modelos (LLM + embeddings) - SIN cargar LLM
2. Ejecutar RAG con embeddings (carga/descarga embeddings internamente)
3. Ensamblar prompt final CON contexto RAG
4. Cargar LLM (SOLO AHORA con prompt listo)
5. Generar respuesta con prompt completo
6. Validar código si aplica
7. Retornar resultado con metadata completa

El componente centraliza la lógica de orquestación y garantiza que el LLM pesado
(~8.5GB) solo se carga cuando el prompt final está completamente ensamblado,
evitando bloquear RAM/VRAM durante I/O de ChromaDB.
"""

import logging
import re
import time
from dataclasses import dataclass, field
from typing import List, Optional

logger = logging.getLogger(__name__)


# ==================== Dataclasses ====================

@dataclass
class SubtaskResult:
    """
    Resultado de ejecución de una subtarea.
    
    Attributes:
        query: Consulta o descripción de la subtarea
        response: Respuesta generada por el LLM
        domain: Dominio técnico detectado
        model_used: Nombre del modelo LLM utilizado
        sources: Fuentes RAG utilizadas con citaciones
        confidence: Score de confianza de la selección de modelo (0.0-1.0)
        code_validation: Resultado de validación de código (None si no hay código)
        execution_time_ms: Tiempo total de ejecución en milisegundos
        rag_retrieval_time_ms: Tiempo de búsqueda RAG en milisegundos
        llm_load_time_ms: Tiempo de carga del LLM en milisegundos
        llm_generation_time_ms: Tiempo de generación del LLM en milisegundos
    """
    query: str
    response: str
    domain: str
    model_used: str
    sources: List  # List[RAGSource] - tipo importado de rag_orchestrator
    confidence: float
    code_validation: Optional['CodeValidation']
    execution_time_ms: float
    rag_retrieval_time_ms: float
    llm_load_time_ms: float
    llm_generation_time_ms: float


@dataclass
class CodeValidation:
    """
    Resultado de validación de código.
    
    Attributes:
        has_vulnerabilities: True si se encontraron vulnerabilidades
        vulnerabilities: Lista de warnings de vulnerabilidades
        severity_level: Nivel de severidad máximo ('low', 'medium', 'high', 'critical')
    """
    has_vulnerabilities: bool
    vulnerabilities: List  # List[VulnerabilityWarning] - tipo importado de vuln_scanner
    severity_level: str  # 'low', 'medium', 'high', 'critical'


@dataclass
class TaskExecutorConfig:
    """
    Configuración para HRMTaskExecutor.
    
    Attributes:
        rag_top_k: Número de chunks a recuperar de RAG (default: 5)
        use_reranking: Usar reranking con cross-encoder para cyber (default: True)
        prompt_template_type: Tipo de template de prompt (default: "conversational")
        temperature: Temperatura para generación (default: 0.7)
        max_tokens: Máximo de tokens a generar (default: 2048)
        scannable_languages: Lenguajes para escanear vulnerabilidades
    """
    rag_top_k: int = 5
    use_reranking: bool = True
    prompt_template_type: str = "conversational"
    temperature: float = 0.7
    max_tokens: int = 2048
    scannable_languages: List[str] = field(
        default_factory=lambda: ['python', 'javascript', 'go', 'bash', 'java', 'c', 'cpp']
    )


@dataclass
class CodeBlock:
    """
    Bloque de código extraído de una respuesta.
    
    Attributes:
        language: Lenguaje del código (detectado del fence code)
        code: Contenido del código
    """
    language: str
    code: str


# ==================== Excepciones ====================

class ModelLoadError(Exception):
    """Error al cargar modelo LLM."""
    pass


class RAGRetrievalError(Exception):
    """Error en búsqueda RAG."""
    pass


class GenerationError(Exception):
    """Error en generación de respuesta."""
    pass


# ==================== HRMTaskExecutor ====================

class HRMTaskExecutor:
    """
    Ejecutor de subtareas HRM con flujo correcto RAG-LLM.
    
    Este componente es crítico para evitar el anti-patrón de inversión RAG-LLM.
    Garantiza que el LLM solo se carga DESPUÉS de:
    1. Selección de modelo
    2. Búsqueda RAG con embeddings
    3. Ensamblaje del prompt final con contexto
    
    Uso:
        executor = HRMTaskExecutor(
            domain_router=router,
            rag_orchestrator=rag,
            prompt_builder=builder,
            model_manager=manager,
            ollama_client=client,
            vuln_scanner=scanner,
            config=TaskExecutorConfig()
        )
        
        result = await executor.execute_subtask(
            query="¿Cómo escanear puertos con nmap?",
            detected_domains=[DomainDetection(domain='cybersecurity', confidence=0.9)]
        )
    """
    
    def __init__(
        self,
        domain_router,  # DomainAwareModelRouter
        rag_orchestrator,  # RAGOrchestrator
        prompt_builder,  # PromptBuilder
        model_manager,  # ModelManager
        ollama_client,  # OllamaClient
        vuln_scanner,  # VulnerabilityScanner
        config: Optional[TaskExecutorConfig] = None
    ):
        """
        Inicializa el ejecutor con todas sus dependencias.
        
        Args:
            domain_router: Router para detección de dominio y selección de modelos
            rag_orchestrator: Orquestador RAG para búsqueda de contexto
            prompt_builder: Constructor de prompts con templates
            model_manager: Gestor de carga/descarga de modelos LLM
            ollama_client: Cliente para generación con Ollama
            vuln_scanner: Scanner de vulnerabilidades en código
            config: Configuración del ejecutor (usa defaults si None)
        """
        self.domain_router = domain_router
        self.rag_orchestrator = rag_orchestrator
        self.prompt_builder = prompt_builder
        self.model_manager = model_manager
        self.ollama_client = ollama_client
        self.vuln_scanner = vuln_scanner
        self.config = config or TaskExecutorConfig()
        self.logger = logging.getLogger(__name__)
    
    async def execute_subtask(
        self,
        query: str,
        detected_domains: Optional[List] = None,  # Optional[List[DomainDetection]]
        conversation_context: Optional[dict] = None  # Optional[ConversationContext]
    ) -> SubtaskResult:
        """
        Ejecuta una subtarea con el flujo correcto RAG-LLM.
        
        FLUJO CRÍTICO (NO MODIFICAR EL ORDEN):
        1. Seleccionar modelos (LLM + embeddings) - SIN cargar LLM
        2. Ejecutar RAG con embeddings (carga/descarga embeddings internamente)
        3. Ensamblar prompt final CON contexto RAG
        4. Cargar LLM (SOLO AHORA con prompt listo)
        5. Generar respuesta con prompt completo
        6. Validar código si aplica
        7. Retornar resultado con metadata completa
        
        Args:
            query: Consulta o descripción de la subtarea
            detected_domains: Dominios detectados previamente (opcional)
            conversation_context: Contexto conversacional (opcional)
            
        Returns:
            SubtaskResult con respuesta, fuentes, validación y métricas de tiempo
            
        Raises:
            ModelLoadError: Si falla la carga del modelo LLM
            RAGRetrievalError: Si falla la búsqueda RAG
            GenerationError: Si falla la generación de respuesta
        """
        start_time = time.time()
        
        # PASO 1: Detectar dominio y SELECCIONAR modelos (sin cargar LLM)
        self.logger.info(f"[Step 1/7] Selecting models for query: {query[:50]}...")
        try:
            model_selection = await self.domain_router.select_model_for_query(
                query=query,
                detected_domains=detected_domains
            )
            self.logger.info(
                f"✓ Selected LLM: {model_selection.llm_model}, "
                f"Embeddings: {model_selection.embedding_model}, "
                f"Domain: {model_selection.domain}"
            )
        except Exception as e:
            self.logger.error(f"✗ Failed to select models: {e}")
            raise
        
        # PASO 2: Ejecutar RAG (carga/descarga embeddings internamente)
        self.logger.info(f"[Step 2/7] Retrieving RAG context from collection: {model_selection.rag_collection}")
        rag_start = time.time()
        try:
            rag_result = await self.rag_orchestrator.retrieve(
                query=query,
                collection=model_selection.rag_collection,
                embedding_model=model_selection.embedding_model,
                top_k=self.config.rag_top_k,
                rerank=self.config.use_reranking
            )
            rag_time = (time.time() - rag_start) * 1000
            self.logger.info(
                f"✓ RAG retrieval completed in {rag_time:.2f}ms, "
                f"found {len(rag_result.sources)} sources"
            )
        except Exception as e:
            self.logger.error(f"✗ RAG retrieval failed: {e}")
            raise RAGRetrievalError(f"Failed to retrieve RAG context: {e}") from e
        
        # PASO 3: Ensamblar prompt final CON contexto RAG
        self.logger.info(f"[Step 3/7] Building final prompt with RAG context")
        try:
            # Extraer historial conversacional si existe
            conversation_history = None
            if conversation_context and hasattr(conversation_context, 'history'):
                conversation_history = conversation_context.history
            
            final_prompt = self.prompt_builder.build_prompt(
                query=query,
                context=rag_result.context_for_llm,
                domain=model_selection.domain,
                template_type=self.config.prompt_template_type,
                conversation_history=conversation_history
            )
            self.logger.debug(f"✓ Prompt assembled, length: {len(final_prompt)} chars")
        except Exception as e:
            self.logger.error(f"✗ Failed to build prompt: {e}")
            raise
        
        # PASO 4: AHORA SÍ cargar LLM (con prompt completo y listo)
        self.logger.info(f"[Step 4/7] Loading LLM model: {model_selection.llm_model}")
        load_start = time.time()
        try:
            load_success = await self.model_manager.ensure_model_loaded(
                model_selection.llm_model
            )
            load_time = (time.time() - load_start) * 1000
            
            if not load_success:
                raise ModelLoadError(
                    f"Failed to load model {model_selection.llm_model}. "
                    f"Check RAM availability and Ollama status."
                )
            self.logger.info(f"✓ Model loaded in {load_time:.2f}ms")
        except ModelLoadError:
            raise
        except Exception as e:
            self.logger.error(f"✗ Model loading failed: {e}")
            raise ModelLoadError(f"Failed to load model: {e}") from e
        
        # PASO 5: Generar respuesta con prompt completo
        self.logger.info(f"[Step 5/7] Generating response with {model_selection.llm_model}")
        gen_start = time.time()
        try:
            response = await self.ollama_client.generate(
                prompt=final_prompt,
                model=model_selection.llm_model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                stream=False
            )
            gen_time = (time.time() - gen_start) * 1000
            self.logger.info(f"✓ Response generated in {gen_time:.2f}ms")
        except Exception as e:
            self.logger.error(f"✗ Generation failed: {e}")
            raise GenerationError(f"Failed to generate response: {e}") from e
        
        # PASO 6: Validar código si la respuesta contiene código
        code_validation = None
        if self._contains_code(response.content):
            self.logger.info(f"[Step 6/7] Validating code in response")
            try:
                code_blocks = self._extract_code_blocks(response.content)
                code_validation = await self._validate_code_blocks(code_blocks)
                
                if code_validation.has_vulnerabilities:
                    self.logger.warning(
                        f"⚠ Found {len(code_validation.vulnerabilities)} vulnerabilities "
                        f"(severity: {code_validation.severity_level})"
                    )
                else:
                    self.logger.info(f"✓ Code validation passed, no vulnerabilities found")
            except Exception as e:
                self.logger.error(f"✗ Code validation failed: {e}")
                # No lanzamos excepción, solo logueamos
        else:
            self.logger.info(f"[Step 6/7] No code blocks detected, skipping validation")
        
        # PASO 7: Retornar resultado con metadata
        total_time = (time.time() - start_time) * 1000
        self.logger.info(
            f"[Step 7/7] ✓ Subtask completed in {total_time:.2f}ms "
            f"(RAG: {rag_time:.0f}ms, Load: {load_time:.0f}ms, Gen: {gen_time:.0f}ms)"
        )
        
        return SubtaskResult(
            query=query,
            response=response.content,
            domain=model_selection.domain,
            model_used=model_selection.llm_model,
            sources=rag_result.sources,
            confidence=model_selection.confidence,
            code_validation=code_validation,
            execution_time_ms=total_time,
            rag_retrieval_time_ms=rag_time,
            llm_load_time_ms=load_time,
            llm_generation_time_ms=gen_time
        )
    
    def _contains_code(self, text: str) -> bool:
        """
        Detecta si el texto contiene bloques de código markdown.
        
        Args:
            text: Texto a analizar
            
        Returns:
            True si contiene bloques de código (```...```)
        """
        # Buscar markdown code blocks (```...```)
        code_block_pattern = r'```[\w]*\n[\s\S]*?\n```'
        return bool(re.search(code_block_pattern, text))
    
    def _extract_code_blocks(self, text: str) -> List[CodeBlock]:
        """
        Extrae bloques de código del texto.
        
        Args:
            text: Texto con bloques de código markdown
            
        Returns:
            Lista de CodeBlock con lenguaje y código extraídos
        """
        code_blocks = []
        pattern = r'```([\w]*)\n([\s\S]*?)\n```'
        matches = re.finditer(pattern, text)
        
        for match in matches:
            language = match.group(1) or 'unknown'
            code = match.group(2)
            code_blocks.append(CodeBlock(language=language, code=code))
            self.logger.debug(f"Extracted {language} code block ({len(code)} chars)")
        
        return code_blocks
    
    async def _validate_code_blocks(
        self,
        code_blocks: List[CodeBlock]
    ) -> CodeValidation:
        """
        Valida bloques de código con VulnerabilityScanner.
        
        Args:
            code_blocks: Lista de bloques de código a validar
            
        Returns:
            CodeValidation con resultado agregado de todas las validaciones
        """
        all_vulnerabilities = []
        max_severity = 'low'
        
        for block in code_blocks:
            if block.language.lower() in self.config.scannable_languages:
                self.logger.debug(f"Scanning {block.language} code block...")
                try:
                    vulns = await self.vuln_scanner.scan_code(
                        code=block.code,
                        language=block.language
                    )
                    all_vulnerabilities.extend(vulns)
                    
                    # Actualizar severidad máxima
                    for vuln in vulns:
                        vuln_severity = getattr(vuln, 'severity', 'low')
                        if self._severity_level(vuln_severity) > self._severity_level(max_severity):
                            max_severity = vuln_severity
                except Exception as e:
                    self.logger.error(f"Failed to scan {block.language} code: {e}")
            else:
                self.logger.debug(f"Skipping {block.language} (not in scannable languages)")
        
        return CodeValidation(
            has_vulnerabilities=len(all_vulnerabilities) > 0,
            vulnerabilities=all_vulnerabilities,
            severity_level=max_severity
        )
    
    def _severity_level(self, severity: str) -> int:
        """
        Convierte severidad a nivel numérico para comparación.
        
        Args:
            severity: Nivel de severidad como string
            
        Returns:
            Nivel numérico (0-4)
        """
        levels = {'low': 1, 'medium': 2, 'high': 3, 'critical': 4}
        return levels.get(severity.lower(), 0)
    
    async def execute_batch(
        self,
        queries: List[str],
        detected_domains: Optional[List] = None  # Optional[List[DomainDetection]]
    ) -> List[SubtaskResult]:
        """
        Ejecuta múltiples subtareas en batch.
        
        Útil para consultas descompuestas por HRM Agent que necesitan
        procesarse secuencialmente.
        
        Args:
            queries: Lista de consultas a ejecutar
            detected_domains: Dominios detectados (compartidos por todas las queries)
            
        Returns:
            Lista de SubtaskResult en el mismo orden que las queries
            
        Example:
            queries = [
                "Explicar qué es nmap",
                "Mostrar ejemplo de escaneo de puertos",
                "Explicar cómo interpretar resultados"
            ]
            results = await executor.execute_batch(queries)
        """
        self.logger.info(f"Executing batch of {len(queries)} subtasks")
        results = []
        
        for i, query in enumerate(queries, 1):
            self.logger.info(f"=== Batch task {i}/{len(queries)} ===")
            try:
                result = await self.execute_subtask(query, detected_domains)
                results.append(result)
            except Exception as e:
                self.logger.error(f"Batch task {i} failed: {e}")
                # Continuar con las demás tareas incluso si una falla
                # Opcionalmente, podrías agregar un SubtaskResult con error
                raise
        
        self.logger.info(f"✓ Batch completed: {len(results)}/{len(queries)} successful")
        return results
