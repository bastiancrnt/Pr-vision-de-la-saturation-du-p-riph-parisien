"""Instant d'ancrage et horizon de chaque cible, selon le scénario de prévision.

Vocabulaire (indices de la grille horaire UTC, début d'intervalle) :
- cible t : heure dont on prévoit k ;
- ancre a : dernière heure dont la mesure est disponible à l'émission de la prévision ;
- horizon h = t - a (>= 1).

Scénarios :
- rolling : prévision émise chaque heure, horizon fixe h -> a = t - h ;
- daily : prévision émise une fois par jour à `issue_hour_local` du jour J + `issue_day_offset`
  pour toutes les heures du jour J ; a = heure d'émission - 1 h - latence. L'horizon varie selon l'heure
  cible (ex. émission à minuit : h = 1 pour 00 h, h = 24 pour 23 h).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.config import ScenarioConfig
from periph.grid import HOUR, HourlyGrid


def anchor_indices(scenario: ScenarioConfig, grid: HourlyGrid) -> np.ndarray:
    """Indice d'ancrage pour chaque ligne cible de la grille (peut être < 0 en début de grille)."""
    t = np.arange(len(grid), dtype=np.int64)
    if scenario.kind == "rolling":
        return t - int(scenario.horizon_hours)
    if scenario.kind == "daily":
        days = grid.times_local.normalize()
        issue_local = days + pd.Timedelta(days=scenario.issue_day_offset) + pd.Timedelta(hours=scenario.issue_hour_local)
        uniq, inv = np.unique(issue_local.to_numpy(), return_inverse=True)
        issue_utc = (pd.DatetimeIndex(uniq).tz_localize(grid.timezone, ambiguous=True, nonexistent="shift_forward")
                     .tz_convert("UTC"))
        issue_pos = np.asarray((issue_utc - grid.start_utc) / HOUR, dtype="float64")
        if not np.all(issue_pos == np.floor(issue_pos)):
            raise ValueError("Heure d'émission non alignée sur la grille horaire")
        return issue_pos.astype(np.int64)[inv] - 1 - int(scenario.latency_hours)
    raise ValueError(f"Type de scénario inconnu : {scenario.kind}")
