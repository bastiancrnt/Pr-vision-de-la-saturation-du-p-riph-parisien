"""Cohérence entre niveaux de prévision et bornes physiques (D20).

Relations garanties par construction et vérifiées ici :
- horaire -> journalier : moyenne des heures réelles d'un (tronçon, jour) = prévision journalière du tronçon ;
- journalier -> hebdomadaire : moyenne des jours pondérée par leurs heures = niveau hebdomadaire de l'unité
  (pour un cercle : en outre moyenne équipondérée de ses tronçons) ;
- tronçons -> cercle (approche ring) : moyenne équipondérée des tronçons = niveau journalier du cercle.
Moyennes de taux d'occupation, jamais des sommes de volumes.

Bornes : un k horaire hors de [k_min, k_max] est ramené à la borne et l'excédent est réparti uniformément
sur les heures encore libres du même (tronçon, jour), ce qui conserve exactement la moyenne journalière.
Si la moyenne journalière elle-même sort des bornes, la conservation est impossible : le jour est signalé.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def clip_preserving_mean(values: np.ndarray, starts: np.ndarray, lo: float, hi: float,
                         max_iter: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Bornage par blocs de lignes (jours) en conservant la moyenne de chaque bloc et colonne.

    Renvoie les valeurs bornées et le masque (blocs, colonnes) des blocs dont la moyenne est hors bornes.
    """
    v = values.astype("float64", copy=True)
    n_rows = v.shape[0]
    block = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, n_rows]))
    counts = np.diff(np.r_[starts, n_rows]).astype("float64")[:, None]
    with np.errstate(invalid="ignore"):
        means = np.add.reduceat(np.nan_to_num(v), starts, axis=0) / counts
    infeasible = (means > hi) | (means < lo)
    for _ in range(max_iter):
        over, under = v > hi, v < lo
        if not (over | under).any():
            break
        excess = np.where(over, v - hi, 0.0) + np.where(under, v - lo, 0.0)
        v = np.clip(v, lo, hi, out=v, where=np.isfinite(v))
        exc = np.add.reduceat(np.nan_to_num(excess), starts, axis=0)
        free = np.where(exc[block] > 0, v < hi, v > lo) & np.isfinite(v)
        n_free = np.add.reduceat(free.astype("float64"), starts, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            add = np.where(n_free > 0, exc / n_free, 0.0)
        v = np.where(free, v + add[block], v)
    v = np.where(np.isfinite(v), np.clip(v, lo, hi), v)
    return v, infeasible


def block_means(values: np.ndarray, starts: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Moyennes (pondérées) par blocs de lignes contigus."""
    n_rows = values.shape[0]
    w = np.ones(n_rows) if weights is None else np.asarray(weights, dtype="float64")
    w = w.reshape(-1, *([1] * (values.ndim - 1)))
    return np.add.reduceat(values * w, starts, axis=0) / np.add.reduceat(np.broadcast_to(w, values.shape), starts, axis=0)


def coherence_report(cells_fc: np.ndarray, daily_fc: np.ndarray, levels: np.ndarray, day_starts: np.ndarray,
                     week_of_day: np.ndarray, n_hours: np.ndarray, unit_of_segment: np.ndarray,
                     ring_daily: np.ndarray | None, directions: np.ndarray, infeasible: np.ndarray,
                     bounds: tuple[float, float]) -> pd.DataFrame:
    """Écarts maximaux entre niveaux (doivent être nuls aux erreurs d'arrondi près, hors jours signalés)."""
    rows = []
    feasible = ~infeasible
    hourly_mean = block_means(cells_fc, day_starts)
    dev = np.abs(hourly_mean - daily_fc)[feasible & np.isfinite(daily_fc)]
    rows.append(("hourly_to_daily", dev.max(initial=0.0), dev.size))
    week_starts = np.flatnonzero(np.r_[True, week_of_day[1:] != week_of_day[:-1]])
    seg_week = block_means(daily_fc, week_starts, n_hours)                       # (W, S)
    unit_week = np.stack([seg_week[:, unit_of_segment == u].mean(axis=1) for u in range(levels.shape[0])], axis=1)
    dev = np.abs(unit_week - levels.T)[np.isfinite(levels.T)]
    rows.append(("daily_to_weekly", dev.max(initial=0.0), dev.size))
    if ring_daily is not None:
        devs = []
        for i, d in enumerate(np.unique(directions)):
            m = daily_fc[:, directions == d].mean(axis=1)
            devs.append(np.abs(m - ring_daily[:, i])[np.isfinite(ring_daily[:, i])])
        dev = np.concatenate(devs)
        rows.append(("segments_to_ring", dev.max(initial=0.0), dev.size))
    lo, hi = bounds
    finite = cells_fc[np.isfinite(cells_fc)]
    rows.append(("hourly_below_min", float((finite < lo - 1e-9).sum()), finite.size))
    rows.append(("hourly_above_max", float((finite > hi + 1e-9).sum()), finite.size))
    rows.append(("days_mean_out_of_bounds", float(infeasible.sum()), infeasible.size))
    return pd.DataFrame(rows, columns=["check", "max_abs_deviation_or_count", "n"])
