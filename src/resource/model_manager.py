"""Model manager for dynamic loading/unloading of LLM models."""

import asyncio
import logging
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Dict, Optional, Set

logger = logging.getLogger(__name__)


@dataclass
class ModelStats:
    """Estadísticas de uso de modelos."""

    model_name: str
    load_count: int
    last_used: datetime
    total_usage_time_seconds: float
    is_loaded: bool


class ModelManager:
    """Gestor de carga/descarga dinámica de modelos con LRU cache."""

    def __init__(
        self,
        ollama_client,  # Type hint omitted to avoid circular import
        resource_monitor,
        max_ram_gb: float = 28.0,
        idle_timeout_minutes: int = 5,
        enable_dynamic_loading: bool = True,
        unload_strategy: str = "lru",
    ):
        """
        Inicializa el gestor de modelos.

        Args:
            ollama_client: Cliente de Ollama para operaciones de modelo
            resource_monitor: Monitor de recursos para verificar RAM
            max_ram_gb: Límite máximo de RAM en GB
            idle_timeout_minutes: Minutos de inactividad antes de descargar
            enable_dynamic_loading: Si habilitar carga/descarga dinámica
            unload_strategy: Estrategia de descarga ('lru' = Least Recently Used)
        """
        self.ollama_client = ollama_client
        self.resource_monitor = resource_monitor
        self.max_ram_gb = max_ram_gb
        self.idle_timeout = timedelta(minutes=idle_timeout_minutes)
        self.enable_dynamic_loading = enable_dynamic_loading
        self.unload_strategy = unload_strategy

        # Estado actual (¡AHORA SOPORTA MÚLTIPLES MODELOS!)
        self.loaded_models: Set[str] = set()
        
        self.model_last_used: OrderedDict[str, datetime] = OrderedDict()
        self.model_load_count: Dict[str, int] = {}
        self.model_usage_time: Dict[str, float] = {}
        self.model_load_time: Dict[str, datetime] = {}

        # Background task para cleanup
        self._cleanup_task: Optional[asyncio.Task] = None
        self._running = False

        logger.info(
            f"ModelManager initialized: max_ram={max_ram_gb}GB, "
            f"idle_timeout={idle_timeout_minutes}min, strategy={unload_strategy}"
        )

    async def start_cleanup_task(self):
        """Inicia la tarea de background para cleanup de modelos inactivos."""
        if self._cleanup_task is None or self._cleanup_task.done():
            self._running = True
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())
            logger.info("Model cleanup task started")

    async def stop_cleanup_task(self):
        """Detiene la tarea de background de cleanup."""
        self._running = False
        if self._cleanup_task and not self._cleanup_task.done():
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            logger.info("Model cleanup task stopped")

    async def _cleanup_loop(self):
        """Loop de background para cleanup periódico de modelos inactivos."""
        while self._running:
            try:
                await asyncio.sleep(60)  # Check every minute
                await self.cleanup_inactive_models()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in cleanup loop: {e}", exc_info=True)

    async def load_model(self, model_name: str) -> bool:
        """
        Carga un modelo LLM en Ollama de forma dinámica gestionando la RAM.

        Args:
            model_name: Nombre del modelo a cargar

        Returns:
            True si carga exitosa, False si falla
        """
        # 1. Verificar si ya está cargado
        if model_name in self.loaded_models:
            logger.debug(f"Model '{model_name}' already loaded")
            self._update_last_used(model_name)
            return True

        # 2. Liberar espacio iterativamente si es necesario (Estrategia LRU real)
        while not self.resource_monitor.can_load_model(model_name):
            lru_model = self.get_lru_model()
            if not lru_model:
                logger.error(
                    f"Insufficient RAM to load '{model_name}' and no active models left to unload. "
                    f"System RAM is maxed out."
                )
                return False
                
            logger.info(f"RAM limit reached. Unloading LRU model '{lru_model}' to make space.")
            await self.unload_model(lru_model)

        # 3. Cargar modelo en Ollama
        logger.info(f"Loading model '{model_name}'...")
        load_start = datetime.now()

        try:
            success = await self.ollama_client.load_model(model_name)
            if not success:
                logger.error(f"Failed to load model '{model_name}'")
                return False

            # 4. Actualizar estado y estadísticas
            self.loaded_models.add(model_name)
            self._update_last_used(model_name)
            self.model_load_time[model_name] = load_start
            self.model_load_count[model_name] = self.model_load_count.get(model_name, 0) + 1

            # Registrar en resource monitor
            self.resource_monitor.register_model_loaded(model_name)

            load_duration = (datetime.now() - load_start).total_seconds()
            logger.info(
                f"Model '{model_name}' loaded successfully in {load_duration:.2f}s. "
                f"Active models: {', '.join(self.loaded_models)}"
            )
            return True

        except Exception as e:
            logger.error(f"Error loading model '{model_name}': {e}", exc_info=True)
            return False

    async def unload_model(self, model_name: str):
        """
        Descarga un modelo de memoria.

        Args:
            model_name: Modelo a descargar
        """
        if model_name not in self.loaded_models:
            logger.debug(f"Model '{model_name}' is not currently loaded.")
            return

        logger.info(f"Unloading model '{model_name}'...")

        try:
            # Actualizar tiempo de uso total
            if model_name in self.model_load_time:
                load_time = self.model_load_time[model_name]
                usage_duration = (datetime.now() - load_time).total_seconds()
                self.model_usage_time[model_name] = (
                    self.model_usage_time.get(model_name, 0) + usage_duration
                )
                del self.model_load_time[model_name]

            # Descargar de Ollama
            await self.ollama_client.unload_model(model_name)

            # Actualizar estado
            self.loaded_models.remove(model_name)

            # Desregistrar del resource monitor
            self.resource_monitor.register_model_unloaded(model_name)

            logger.info(f"Model '{model_name}' unloaded successfully")

        except Exception as e:
            logger.error(f"Error unloading model '{model_name}': {e}", exc_info=True)

    async def ensure_model_loaded(self, model_name: str) -> bool:
        """
        Asegura que un modelo esté cargado y listo.
        """
        if model_name in self.loaded_models:
            self._update_last_used(model_name)
            logger.debug(f"Model '{model_name}' already loaded and ready")
            return True

        if not self.enable_dynamic_loading:
            logger.error(f"Model '{model_name}' not loaded and dynamic loading is disabled")
            return False

        return await self.load_model(model_name)

    async def cleanup_inactive_models(self):
        """
        Descarga modelos inactivos según timeout configurado.
        Ejecutado periódicamente en background.
        """
        if not self.enable_dynamic_loading:
            return

        now = datetime.now()
        models_to_unload = []

        # Identificar solo los modelos que están CARGADOS y llevan tiempo inactivos
        for model_name in list(self.loaded_models):
            last_used = self.model_last_used.get(model_name)
            if last_used and (now - last_used) > self.idle_timeout:
                models_to_unload.append(model_name)

        # Descargar modelos inactivos
        for model_name in models_to_unload:
            logger.info(
                f"Unloading inactive model '{model_name}' "
                f"(idle for {self.idle_timeout.total_seconds()/60:.1f} minutes)"
            )
            await self.unload_model(model_name)

    def get_loaded_models(self) -> Set[str]:
        """
        Retorna los nombres de los modelos actualmente cargados.
        """
        return self.loaded_models.copy()

    def get_model_stats(self) -> Dict[str, ModelStats]:
        """
        Retorna estadísticas de uso de modelos.
        """
        stats = {}
        for model_name in set(list(self.model_last_used.keys()) + list(self.model_load_count.keys())):
            stats[model_name] = ModelStats(
                model_name=model_name,
                load_count=self.model_load_count.get(model_name, 0),
                last_used=self.model_last_used.get(model_name, datetime.min),
                total_usage_time_seconds=self.model_usage_time.get(model_name, 0.0),
                is_loaded=(model_name in self.loaded_models),
            )
        return stats

    def get_lru_model(self) -> Optional[str]:
        """
        Retorna el modelo CARGADO menos recientemente usado (LRU).
        """
        if not self.model_last_used or not self.loaded_models:
            return None
        
        # OrderedDict mantiene orden de inserción (el primero es el más antiguo)
        for model_name in self.model_last_used:
            if model_name in self.loaded_models:
                return model_name
        return None

    def _update_last_used(self, model_name: str):
        """Actualiza timestamp de último uso de un modelo."""
        now = datetime.now()
        if model_name in self.model_last_used:
            del self.model_last_used[model_name]
        self.model_last_used[model_name] = now

    def get_idle_time(self, model_name: str) -> Optional[timedelta]:
        """Retorna tiempo de inactividad de un modelo."""
        if model_name not in self.model_last_used:
            return None
        return datetime.now() - self.model_last_used[model_name]

    async def __aenter__(self):
        """Context manager entry."""
        await self.start_cleanup_task()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        await self.stop_cleanup_task()