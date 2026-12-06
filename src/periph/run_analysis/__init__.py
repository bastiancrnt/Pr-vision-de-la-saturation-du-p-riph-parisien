"""Couche d'analyse d'un dossier d'exécution (D29) : analyses par famille et rapport PDF principal.

Indépendante de la simulation : régénérable à partir d'un dossier d'exécution existant, sans réentraînement ni
recalcul des prévisions. Point d'entrée : `analyse_run` (ou `python -m periph.run_analysis <dossier>`).
"""
from periph.run_analysis.runner import AnalysisError, analyse_run

__all__ = ["AnalysisError", "analyse_run"]
