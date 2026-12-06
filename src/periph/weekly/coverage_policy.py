"""Règles d'admissibilité de la politique de couverture adaptative (D23) — fonctions pures, sans lecture de fichier.

- Journée suffisamment renseignée : heures RÉELLEMENT observées >= seuil (19 h par défaut). Les heures
  reconstruites ne comptent jamais. Jours de changement d'heure : seuil proportionnel aux heures réelles du jour
  (`proportional` : 19 x 23 / 24 = 18,2 h, 19 x 25 / 24 = 19,8 h) ou identique (`absolute`).
- Maille cercle (proposition provisoire) : heures équivalentes observées = somme, sur les heures du jour, de la part
  des tronçons du cercle réellement observés (`equivalent`) ; `binary` compte une heure dès qu'un tronçon est
  observé. Le filtre spatial horaire n'existe plus par défaut ; `spatial_filter_min_share` le réactive : une heure
  dont la part observée est inférieure au seuil ne compte pas.
- Semaine admissible : au moins `min_sufficient_days_per_week` journées suffisamment renseignées ; une semaine sans
  observation ou tronquée par le bord de la grille n'est jamais admissible.
"""
from __future__ import annotations

import numpy as np

from periph.config import AdaptiveCoverageConfig

EPS = 1e-9
REASONS = ("admissible", "truncated_grid_edge", "empty_week", "insufficient_days", "full_day_reconstruction_disabled")


def day_hour_threshold(n_hours: np.ndarray, cfg: AdaptiveCoverageConfig) -> np.ndarray:
    """Seuil d'heures observées de chaque jour (23, 24 ou 25 heures locales)."""
    n = np.asarray(n_hours, dtype="float64")
    if cfg.dst_day_threshold == "proportional":
        return cfg.min_observed_hours_per_day * n / 24.0
    return np.full(n.shape, float(cfg.min_observed_hours_per_day))


def sufficient_days(observed_hours: np.ndarray, n_hours: np.ndarray, cfg: AdaptiveCoverageConfig) -> np.ndarray:
    """(D, U) journées suffisamment renseignées ; `observed_hours` : heures observées ou équivalentes (D, U)."""
    thr = day_hour_threshold(n_hours, cfg)
    return np.asarray(observed_hours, dtype="float64") >= thr[:, None] - EPS


def ring_hour_weights(observed_share: np.ndarray, cfg: AdaptiveCoverageConfig) -> np.ndarray:
    """Contribution de chaque heure aux heures observées d'un cercle (part de tronçons observés dans [0, 1])."""
    share = np.asarray(observed_share, dtype="float64")
    w = share if cfg.ring_hours == "equivalent" else (share > 0).astype("float64")
    if cfg.spatial_filter_min_share is not None:
        w = np.where(share >= cfg.spatial_filter_min_share - EPS, w, 0.0)
    return w


def week_admissibility(n_sufficient_days: np.ndarray, n_observed_cells: np.ndarray, truncated: np.ndarray,
                       cfg: AdaptiveCoverageConfig, n_full_missing_days: np.ndarray | None = None,
                       allow_full_days: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(admissible, motif) par (semaine, unité). Ordre des motifs : bord de grille, semaine vide, journées
    insuffisantes, journée entière non reconstructible (si la reconstruction des journées entières est interdite)."""
    n_suff = np.asarray(n_sufficient_days)
    shape = n_suff.shape
    trunc = np.broadcast_to(np.asarray(truncated, bool).reshape(-1, *([1] * (n_suff.ndim - 1))), shape)
    empty = np.asarray(n_observed_cells) <= 0
    insufficient = n_suff < cfg.min_sufficient_days_per_week
    full_blocked = np.zeros(shape, bool)
    if not allow_full_days and n_full_missing_days is not None:
        full_blocked = np.asarray(n_full_missing_days) > 0
    reason = np.select([trunc, empty, insufficient, full_blocked], list(REASONS[1:]), default=REASONS[0])
    return reason == REASONS[0], reason


def block_sum(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Sommes par blocs de lignes contigus (axe 0)."""
    return np.add.reduceat(np.asarray(values, dtype="float64"), starts, axis=0)
