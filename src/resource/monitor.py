"""Resource monitoring for RAM usage tracking."""

import logging
from typing import Dict, Optional

import psutil

logger = logging.getLogger(__name__)


class ResourceMonitor:
    """Monitor de recursos del sistema con soporte multi-modelo."""

    # Estimaciones de memoria por modelo (en GB)
    MODEL_MEMORY_ESTIMATES = {
        # LLM Models (Q8_0 quantization)
        "redsage-qwen3-8b-q8_0": 8.5,
        "llama-3.1-8b-golang-coder-q8_0": 8.5,
        "llama-3.1-8b-computer-networks-q8_0": 8.5,
        "senecallm-qwen2.5-7b-q8_0": 7.5,
        # Embedding Models (FP16/FP32)
        "securebert2.0-cross-encoder": 0.5,
        "securebert2.0-code-vuln-detection": 0.5,
        "qwen2.5-coder-shell": 0.4,
        "nomic-embed-text": 0.55,
    }

    def __init__(self, max_ram_gb: float = 28.0):
        """
        Inicializa el monitor de recursos.

        Args:
            max_ram_gb: Límite máximo de RAM en GB para todo el sistema
        """
        self.max_ram_gb = max_ram_gb
        self.process = psutil.Process()
        self.model_memory_usage: Dict[str, float] = {}
        logger.info(f"ResourceMonitor initialized with max_ram_gb={max_ram_gb}")

    def get_current_ram_usage(self) -> float:
        """
        Retorna el uso actual de RAM SOLO del proceso de Python en GB.
        (Útil para depuración, pero no para decidir si cargar modelos)
        """
        ram_bytes = self.process.memory_info().rss
        return ram_bytes / (1024**3)

    def get_system_ram_usage(self) -> float:
        """
        Retorna el uso total de RAM del sistema (OS) en GB.
        """
        memory = psutil.virtual_memory()
        return memory.used / (1024**3)

    def get_system_ram_percent(self) -> float:
        """
        Retorna el porcentaje de uso de RAM de todo el sistema.
        """
        memory = psutil.virtual_memory()
        return memory.percent

    def estimate_model_memory(self, model_name: str) -> float:
        """
        Estima el uso de memoria de un modelo específico.
        """
        # Buscar coincidencia exacta
        if model_name in self.MODEL_MEMORY_ESTIMATES:
            return self.MODEL_MEMORY_ESTIMATES[model_name]

        # Buscar coincidencia parcial
        base_name = model_name.lower().replace("-q8_0", "").replace("-q4_0", "")
        for key, value in self.MODEL_MEMORY_ESTIMATES.items():
            if base_name in key.lower():
                return value

        # Default: asumir un modelo LLM pesado de 8B por seguridad
        logger.warning(
            f"No memory estimate found for model '{model_name}', using default 8.5GB"
        )
        return 8.5

    def check_ram_limit(self) -> bool:
        """
        Verifica si el uso total del sistema excede nuestro límite configurado.
        """
        current = self.get_system_ram_usage()
        exceeds_limit = current >= self.max_ram_gb
        if exceeds_limit:
            logger.warning(
                f"RAM limit exceeded: {current:.2f}GB >= {self.max_ram_gb}GB"
            )
        return exceeds_limit

    def can_load_model(self, model_name: str) -> bool:
        """
        Verifica si hay suficiente RAM en el SISTEMA para cargar un modelo nuevo.
        """
        # CORRECCIÓN: Usamos la memoria del sistema, no la del proceso de Python
        current_system_usage = self.get_system_ram_usage()
        model_size = self.estimate_model_memory(model_name)
        buffer = 2.0  # 2GB de margen de seguridad para operaciones del OS

        # Verificamos si al sumar lo que ya gasta la PC + el modelo nuevo + el buffer, superamos tu límite
        available = (current_system_usage + model_size + buffer) <= self.max_ram_gb
        
        if not available:
            logger.warning(
                f"Insufficient RAM to load '{model_name}': "
                f"System_used={current_system_usage:.2f}GB, Model_est={model_size:.2f}GB, "
                f"Buffer={buffer:.2f}GB. Total needed > {self.max_ram_gb}GB limit."
            )
        else:
            logger.debug(
                f"Sufficient RAM to load '{model_name}': "
                f"System_used={current_system_usage:.2f}GB, Limit={self.max_ram_gb}GB"
            )

        return available

    def get_available_ram(self) -> float:
        """
        Calcula cuánta RAM nos queda disponible antes de chocar con nuestro límite.
        """
        current = self.get_system_ram_usage()
        return max(0.0, self.max_ram_gb - current)

    def register_model_loaded(self, model_name: str, actual_memory: Optional[float] = None):
        """Registra en el diccionario interno que un modelo se ha cargado."""
        if actual_memory is None:
            actual_memory = self.estimate_model_memory(model_name)
        
        self.model_memory_usage[model_name] = actual_memory
        logger.info(f"Model '{model_name}' registered consuming approx {actual_memory:.2f}GB")

    def register_model_unloaded(self, model_name: str):
        """Elimina un modelo del diccionario interno cuando se descarga."""
        if model_name in self.model_memory_usage:
            memory = self.model_memory_usage.pop(model_name)
            logger.info(f"Model '{model_name}' unregistered (approx {memory:.2f}GB freed)")

    def get_loaded_models_memory(self) -> Dict[str, float]:
        """Retorna una copia de los modelos actualmente en memoria."""
        return self.model_memory_usage.copy()

    def get_total_models_memory(self) -> float:
        """Suma de la memoria estimada de todos los modelos cargados."""
        return sum(self.model_memory_usage.values())

    def get_memory_stats(self) -> Dict[str, float]:
        """Retorna un resumen del estado actual de la memoria."""
        return {
            "current_process_ram_gb": self.get_current_ram_usage(),
            "system_ram_gb": self.get_system_ram_usage(),
            "system_ram_percent": self.get_system_ram_percent(),
            "available_ram_before_limit_gb": self.get_available_ram(),
            "max_ram_limit_gb": self.max_ram_gb,
            "tracked_models_memory_gb": self.get_total_models_memory(),
            "exceeds_limit": self.check_ram_limit(),
        }