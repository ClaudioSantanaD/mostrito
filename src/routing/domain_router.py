"""Domain-aware model router for intelligent model selection."""

import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class DomainDetection:
    """Resultado de detección de dominio.

    Attributes:
        domain: Nombre del dominio técnico detectado (cybersecurity, golang, etc.)
        confidence: Score de confianza entre 0.0 y 1.0
        keywords: Lista de keywords que activaron la detección
    """

    domain: str
    confidence: float
    keywords: List[str]

    def __post_init__(self):
        """Validación de campos después de inicialización."""
        if not isinstance(self.domain, str) or not self.domain.strip():
            raise ValueError("Domain must be a non-empty string")

        if not isinstance(self.confidence, (int, float)) or not (0.0 <= self.confidence <= 1.0):
            raise ValueError("Confidence must be a number between 0.0 and 1.0")

        if not isinstance(self.keywords, list):
            raise ValueError("Keywords must be a list")

        # Normalize keywords to lowercase for consistency
        self.keywords = [kw.lower().strip() for kw in self.keywords if kw.strip()]

    def is_high_confidence(self, threshold: float = 0.8) -> bool:
        """Determina si la detección tiene alta confianza."""
        return self.confidence >= threshold

    def has_keyword(self, keyword: str) -> bool:
        """Verifica si contiene una keyword específica."""
        return keyword.lower() in self.keywords

    def get_primary_keywords(self, max_count: int = 3) -> List[str]:
        """Retorna las keywords más relevantes (primeras N)."""
        return self.keywords[:max_count]



@dataclass
class ModelSelection:
    """Selección de modelos para una consulta/subtarea.
    
    Attributes:
        llm_model: Nombre del modelo LLM seleccionado
        embedding_model: Nombre del modelo de embeddings seleccionado
        rag_collection: Nombre de la colección ChromaDB para RAG
        domain: Dominio técnico asociado
        confidence: Score de confianza de la selección (0.0-1.0)
    """

    llm_model: str
    embedding_model: str
    rag_collection: str
    domain: str
    confidence: float
    
    def __post_init__(self):
        """Validación de campos después de inicialización."""
        if not isinstance(self.llm_model, str) or not self.llm_model.strip():
            raise ValueError("LLM model must be a non-empty string")
        
        if not isinstance(self.embedding_model, str) or not self.embedding_model.strip():
            raise ValueError("Embedding model must be a non-empty string")
        
        if not isinstance(self.rag_collection, str) or not self.rag_collection.strip():
            raise ValueError("RAG collection must be a non-empty string")
        
        if not isinstance(self.domain, str) or not self.domain.strip():
            raise ValueError("Domain must be a non-empty string")
        
        if not isinstance(self.confidence, (int, float)) or not (0.0 <= self.confidence <= 1.0):
            raise ValueError("Confidence must be a number between 0.0 and 1.0")
    
    def is_high_confidence(self, threshold: float = 0.8) -> bool:
        """Determina si la selección tiene alta confianza."""
        return self.confidence >= threshold
    
    def is_specialized_model(self) -> bool:
        """Determina si usa un modelo especializado (no el modelo por defecto)."""
        default_models = ["redsage-qwen3-8b-q8_0", "nomic-embed-text"]
        return self.llm_model not in default_models or self.embedding_model not in default_models
    
    def get_model_info(self) -> Dict[str, str]:
        """Retorna información resumida de los modelos seleccionados."""
        return {
            "llm": self.llm_model,
            "embedding": self.embedding_model,
            "collection": self.rag_collection,
            "domain": self.domain,
            "confidence": f"{self.confidence:.2f}"
        }
    
    def matches_domain(self, target_domain: str) -> bool:
        """Verifica si la selección corresponde al dominio objetivo."""
        return self.domain.lower() == target_domain.lower()


class DomainAwareModelRouter:
    """Router inteligente para selección de modelos por dominio."""

    # Mapeo de dominios a modelos LLM (nombres base, se resolverán desde config)
    DOMAIN_TO_LLM_BASE = {
        "cybersecurity": "cybersecurity",
        "python": "python",
        "bash": "bash",
        "golang": "golang",
        "networking": "networking",
    }

    # Mapeo de dominios a modelos de embeddings (nombres base)
    DOMAIN_TO_EMBEDDINGS_BASE = {
        "cybersecurity": "cybersecurity",
        "python": "general",
        "bash": "bash",
        "golang": "general",
        "networking": "general",
    }

    def __init__(
        self,
        model_manager,
        domain_keywords: Dict[str, List[str]],
        llm_models_config: Dict[str, Dict[str, str]],
        embeddings_config: Dict[str, Dict[str, str]],
        confidence_threshold: float = 0.6,
        multi_domain_strategy: str = "decompose",
    ):
        """
        Inicializa el router de modelos.

        Args:
            model_manager: Gestor de modelos para carga/descarga dinámica
            domain_keywords: Diccionario de keywords por dominio
            llm_models_config: Configuración de modelos LLM por dominio
            embeddings_config: Configuración de modelos de embeddings
            confidence_threshold: Umbral mínimo de confianza para detección
            multi_domain_strategy: Estrategia para consultas multi-dominio
        """
        self.model_manager = model_manager
        self.domain_keywords = domain_keywords
        self.llm_models_config = llm_models_config
        self.embeddings_config = embeddings_config
        self.confidence_threshold = confidence_threshold
        self.multi_domain_strategy = multi_domain_strategy

        # Construir mapeo de dominios a nombres reales de modelos
        self._build_model_mappings()

        # Compilar patrones regex para cada dominio
        self._compile_domain_patterns()

        logger.info(
            f"DomainAwareModelRouter initialized: "
            f"threshold={confidence_threshold}, strategy={multi_domain_strategy}"
        )

    def _build_model_mappings(self):
        """Construye mapeos de dominios a nombres reales de modelos desde config."""
        self.domain_to_llm: Dict[str, str] = {}
        self.domain_to_embeddings: Dict[str, str] = {}

        # Mapear LLM models
        for domain, base_domain in self.DOMAIN_TO_LLM_BASE.items():
            if base_domain in self.llm_models_config:
                # Usar modelo primario del config
                self.domain_to_llm[domain] = self.llm_models_config[base_domain].get(
                    "primary", f"{base_domain}-default"
                )
            else:
                logger.warning(
                    f"No LLM config found for domain '{base_domain}', using default"
                )
                self.domain_to_llm[domain] = "redsage-qwen3-8b-q8_0"

        # Mapear embedding models
        for domain, embed_key in self.DOMAIN_TO_EMBEDDINGS_BASE.items():
            if embed_key in self.embeddings_config:
                self.domain_to_embeddings[domain] = self.embeddings_config[
                    embed_key
                ].get("model", "nomic-embed-text")
            else:
                logger.warning(
                    f"No embeddings config found for '{embed_key}', using default"
                )
                self.domain_to_embeddings[domain] = "nomic-embed-text"

        logger.debug(f"LLM mappings: {self.domain_to_llm}")
        logger.debug(f"Embeddings mappings: {self.domain_to_embeddings}")

    def _compile_domain_patterns(self):
        """Compila patrones regex para detección eficiente de keywords."""
        self.domain_patterns: Dict[str, re.Pattern] = {}

        for domain, keywords in self.domain_keywords.items():
            # Crear patrón regex case-insensitive
            # Usar \b solo al inicio para permitir variaciones (vulnerability -> vulnerabilities)
            escaped_keywords = []
            for kw in keywords:
                # Escapar caracteres especiales pero permitir variaciones al final
                escaped_kw = re.escape(kw)
                # Permitir variaciones plurales y conjugaciones
                escaped_keywords.append(r"\b" + escaped_kw + r"\w*")
            
            pattern = "(" + "|".join(escaped_keywords) + ")"
            self.domain_patterns[domain] = re.compile(pattern, re.IGNORECASE)

    def detect_domain(self, query: str) -> List[DomainDetection]:
        """
        Detecta dominio(s) técnico(s) de una consulta.

        Utiliza keyword matching con scoring de confianza basado en:
        - Número de keywords encontradas
        - Frecuencia de keywords
        - Posición de keywords (inicio de query tiene más peso)

        Args:
            query: Consulta del usuario

        Returns:
            Lista de dominios detectados con scores de confianza,
            ordenados por confianza descendente

        Example:
            >>> router.detect_domain("¿Cómo escanear puertos con nmap en Python?")
            [
                DomainDetection(domain='cybersecurity', confidence=0.85, keywords=['escanear']),
                DomainDetection(domain='python', confidence=0.90, keywords=['Python']),
                DomainDetection(domain='networking', confidence=0.75, keywords=['puertos'])
            ]
        """
        detections = []
        query_lower = query.lower()
        query_length = len(query.split())

        for domain, pattern in self.domain_patterns.items():
            # Encontrar todas las coincidencias
            matches = pattern.findall(query)

            if not matches:
                continue

            # Calcular score de confianza
            unique_keywords = set(m.lower() for m in matches)
            keyword_count = len(matches)
            unique_count = len(unique_keywords)

            # Factores de confianza:
            # 1. Número de keywords únicas (más importante)
            # 2. Frecuencia total de keywords
            # 3. Proporción respecto a longitud de query
            base_score = min(unique_count * 0.35, 0.9)  # Max 0.9 por keywords únicas
            frequency_bonus = min(keyword_count * 0.08, 0.2)  # Max 0.2 por frecuencia
            density_bonus = min((keyword_count / max(query_length, 1)) * 0.3, 0.3)

            confidence = min(base_score + frequency_bonus + density_bonus, 1.0)

            # Bonus si keyword aparece al inicio de la query (primeras 5 palabras)
            query_start = " ".join(query_lower.split()[:5])
            if any(kw.lower() in query_start for kw in unique_keywords):
                confidence = min(confidence + 0.15, 1.0)

            detections.append(
                DomainDetection(
                    domain=domain,
                    confidence=confidence,
                    keywords=list(unique_keywords),
                )
            )

        # Ordenar por confianza descendente
        detections.sort(key=lambda d: d.confidence, reverse=True)

        # Filtrar por umbral de confianza
        detections = [d for d in detections if d.confidence >= self.confidence_threshold]

        # Log detecciones
        if detections:
            domains_str = ", ".join(
                f"{d.domain}({d.confidence:.2f})" for d in detections
            )
            logger.info(f"Detected domains: {domains_str}")
        else:
            logger.warning(f"No domains detected for query: {query[:50]}...")

        return detections

    async def select_model_for_query(
        self,
        query: str,
        detected_domains: Optional[List[DomainDetection]] = None,
    ) -> ModelSelection:
        """
        Selecciona modelo LLM apropiado para una consulta.

        Strategy:
            - Si un dominio tiene confianza > 0.8, usar modelo especializado
            - Si múltiples dominios, priorizar por confianza
            - Para consultas multi-dominio con strategy='decompose',
              retornar modelo del dominio principal (HRM descompondrá)
            - Si no se detecta dominio, usar modelo por defecto (RedSage)

        Args:
            query: Consulta del usuario
            detected_domains: Dominios detectados (si None, detectar automáticamente)

        Returns:
            ModelSelection con modelo LLM y embeddings seleccionados
        """
        # Detectar dominios si no se proporcionaron
        if detected_domains is None:
            detected_domains = self.detect_domain(query)

        # Caso 1: No se detectó ningún dominio -> usar modelo por defecto
        if not detected_domains:
            logger.info("No domain detected, using default model (RedSage)")
            default_llm = self.domain_to_llm.get("cybersecurity", "redsage-qwen3-8b-q8_0")
            default_embedding = self.domain_to_embeddings.get("cybersecurity", "securebert2.0-cross-encoder")
            return ModelSelection(
                llm_model=default_llm,
                embedding_model=default_embedding,
                rag_collection=self.get_rag_collection("cybersecurity"),
                domain="cybersecurity",
                confidence=0.5,
            )

        # Caso 2: Dominio único o dominio principal claro
        primary_domain = detected_domains[0]

        # Si hay múltiples dominios pero el primero tiene alta confianza, usarlo
        if len(detected_domains) > 1:
            if primary_domain.confidence >= 0.8:
                logger.info(
                    f"Primary domain '{primary_domain.domain}' has high confidence "
                    f"({primary_domain.confidence:.2f}), using specialized model"
                )
            else:
                logger.info(
                    f"Multi-domain query detected, using primary domain "
                    f"'{primary_domain.domain}' (confidence={primary_domain.confidence:.2f})"
                )

        # Seleccionar modelos para el dominio principal
        llm_model = self.domain_to_llm.get(
            primary_domain.domain, self.domain_to_llm.get("cybersecurity", "redsage-qwen3-8b-q8_0")
        )
        embedding_model = self.get_embedding_model(primary_domain.domain)
        rag_collection = self.get_rag_collection(primary_domain.domain)

        selection = ModelSelection(
            llm_model=llm_model,
            embedding_model=embedding_model,
            rag_collection=rag_collection,
            domain=primary_domain.domain,
            confidence=primary_domain.confidence,
        )

        logger.info(
            f"Selected model: {selection.llm_model} for domain '{selection.domain}'"
        )

        # NOTA: No cargamos el modelo aquí para evitar el anti-patrón RAG-LLM
        # El modelo se cargará DESPUÉS de que RAG genere el contexto y se ensamble el prompt final
        # Esto evita bloquear ~8.5GB de RAM/VRAM esperando I/O de ChromaDB

        return selection

    async def select_model_for_subtask(
        self,
        subtask_description: str,
        subtask_domain: Optional[str] = None,
    ) -> ModelSelection:
        """
        Selecciona modelo para una subtarea específica.

        Permite usar modelos diferentes para cada subtarea en
        consultas multi-dominio.

        Args:
            subtask_description: Descripción de la subtarea
            subtask_domain: Dominio de la subtarea (si se conoce)

        Returns:
            ModelSelection para la subtarea
        """
        # Si se proporciona dominio explícito, usarlo
        if subtask_domain:
            logger.info(f"Using explicit domain '{subtask_domain}' for subtask")
            llm_model = self.domain_to_llm.get(
                subtask_domain, self.domain_to_llm.get("cybersecurity", "redsage-qwen3-8b-q8_0")
            )
            embedding_model = self.get_embedding_model(subtask_domain)
            rag_collection = self.get_rag_collection(subtask_domain)

            selection = ModelSelection(
                llm_model=llm_model,
                embedding_model=embedding_model,
                rag_collection=rag_collection,
                domain=subtask_domain,
                confidence=1.0,  # Confianza máxima si es explícito
            )

            # NOTA: No cargamos el modelo aquí para evitar el anti-patrón RAG-LLM
            # El modelo se cargará DESPUÉS de que RAG genere el contexto y se ensamble el prompt final
            
            return selection

        # Si no, detectar dominio de la subtarea
        return await self.select_model_for_query(subtask_description)

    def get_embedding_model(self, domain: str) -> str:
        """
        Retorna modelo de embeddings apropiado para dominio.

        Args:
            domain: Dominio técnico

        Returns:
            Nombre del modelo de embeddings
        """
        return self.domain_to_embeddings.get(domain, "nomic-embed-text")

    def get_rag_collection(self, domain: str) -> str:
        """
        Retorna nombre de colección ChromaDB para dominio.

        Args:
            domain: Dominio técnico

        Returns:
            Nombre de la colección
        """
        return f"{domain}_docs"

    def is_multi_domain_query(
        self, detected_domains: List[DomainDetection], threshold: float = 0.7
    ) -> bool:
        """
        Determina si una consulta es multi-dominio.

        Una consulta se considera multi-dominio si:
        - Tiene 2+ dominios detectados
        - El segundo dominio tiene confianza >= threshold

        Args:
            detected_domains: Dominios detectados
            threshold: Umbral de confianza para segundo dominio

        Returns:
            True si es consulta multi-dominio
        """
        if len(detected_domains) < 2:
            return False

        return detected_domains[1].confidence >= threshold

    def get_domain_priority(self, detected_domains: List[DomainDetection]) -> str:
        """
        Retorna estrategia de priorización para consulta multi-dominio.

        Args:
            detected_domains: Dominios detectados

        Returns:
            Estrategia: 'single', 'primary', o 'decompose'
        """
        if len(detected_domains) == 0:
            return "single"

        if len(detected_domains) == 1:
            return "single"

        # Si el dominio principal tiene confianza muy alta, usarlo solo
        if detected_domains[0].confidence >= 0.85:
            return "primary"

        # Si múltiples dominios con confianza similar, descomponer
        if self.is_multi_domain_query(detected_domains, threshold=0.7):
            return "decompose"

        return "primary"

    def get_all_detected_domains(
        self, detected_domains: List[DomainDetection]
    ) -> List[str]:
        """
        Retorna lista de todos los dominios detectados.

        Args:
            detected_domains: Dominios detectados

        Returns:
            Lista de nombres de dominios
        """
        return [d.domain for d in detected_domains]

    def get_domain_confidence(
        self, detected_domains: List[DomainDetection], domain: str
    ) -> float:
        """
        Retorna confianza de un dominio específico.

        Args:
            detected_domains: Dominios detectados
            domain: Dominio a buscar

        Returns:
            Confianza del dominio (0.0 si no detectado)
        """
        for d in detected_domains:
            if d.domain == domain:
                return d.confidence
        return 0.0
