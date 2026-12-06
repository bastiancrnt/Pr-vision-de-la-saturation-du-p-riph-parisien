"""Profils historiques de k par tronçon x créneau hebdomadaire (jour de semaine local x heure locale).

Un profil est TOUJOURS ajusté sur un masque de lignes explicite (période de préparation ou d'entraînement)
pour qu'aucune donnée de validation ou de backtest ne l'influence.
"""
from __future__ import annotations

import numpy as np

from periph.grid import HourlyGrid

N_SLOTS = 7 * 24


def weekly_slots(grid: HourlyGrid) -> np.ndarray:
    """Créneau hebdomadaire local de chaque ligne de la grille : jour * 24 + heure (0..167)."""
    return grid.dow_local.astype(np.int16) * 24 + grid.hour_local.astype(np.int16)


def fit_profile(values: np.ndarray, slots: np.ndarray, row_mask: np.ndarray, min_count: int = 1) -> np.ndarray:
    """Moyenne par (tronçon, créneau) des valeurs finies des lignes sélectionnées ; forme (S, 168).

    Les créneaux sans au moins `min_count` valeurs valent NaN (jamais 0).
    """
    v = values[row_mask]
    sl = slots[row_mask].astype(np.int64)
    n_seg = values.shape[1]
    finite = np.isfinite(v)
    idx = (sl[:, None] * n_seg + np.arange(n_seg)[None, :])[finite]
    sums = np.bincount(idx, weights=v[finite].astype("float64"), minlength=N_SLOTS * n_seg)
    counts = np.bincount(idx, minlength=N_SLOTS * n_seg)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(counts >= min_count, sums / np.maximum(counts, 1), np.nan)
    return mean.reshape(N_SLOTS, n_seg).T.copy()


def profile_matrix(profile: np.ndarray, slots: np.ndarray) -> np.ndarray:
    """Valeur du profil pour chaque (ligne, tronçon) ; forme (T, S)."""
    return profile[:, slots].T.astype(np.float32)
