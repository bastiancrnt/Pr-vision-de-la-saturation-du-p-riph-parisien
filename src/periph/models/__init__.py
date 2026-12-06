"""Modèles de prévision. L'import enregistre les familles disponibles dans `REGISTRY`."""
from periph.models import baselines, linear  # noqa: F401 — enregistrement des familles
from periph.models.base import REGISTRY, ForecastModel, create_model, register

__all__ = ["REGISTRY", "ForecastModel", "create_model", "register"]
