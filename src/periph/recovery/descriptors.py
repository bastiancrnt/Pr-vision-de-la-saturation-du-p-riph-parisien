"""Descripteurs des données manquantes par unité hebdomadaire (tronçon-semaine, cercle-semaine).

Les MÊMES fonctions décrivent les semaines réelles (typologie, politiques P1-P3) et les semaines
masquées artificiellement (campagne) : l'indicateur de fiabilité appris sur les masquages s'applique
ainsi aux semaines réelles sans changement de définition.

« Manquant » = cellule sans observation valide (absente, k vide, barrée, invalide, hors bornes). Le
dénominateur est le nombre d'heures locales attendues de la semaine (167/168/169), comme dans le pipeline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.recovery.data import RecoveryData
from periph.topology import neighbour_columns


def run_length_in_blocks(missing: np.ndarray, block_first_row: np.ndarray) -> np.ndarray:
    """Longueur courante de la suite de True terminée en t, remise à zéro au début de chaque bloc."""
    t = np.arange(missing.shape[0])[:, None]
    lnm = np.maximum.accumulate(np.where(~missing, t, -1), axis=0)
    base = np.maximum(lnm, block_first_row[:, None] - 1)
    out = (t - base).astype(np.int32)
    out[~missing] = 0
    return out


def neighbour_any_observed(k_all: np.ndarray, data: RecoveryData, depth: int) -> np.ndarray:
    """(T, S_t) : au moins un voisin (|d| <= depth, même anneau, tous tronçons) observé à la même heure."""
    dist = [d for d in range(-depth, depth + 1) if d != 0]
    cols = neighbour_columns(data.segments_all, data.neighbours, dist)
    fin = np.isfinite(k_all)
    out = np.zeros((k_all.shape[0], len(data.tcols)), dtype=bool)
    for j, c in enumerate(data.tcols):
        if len(cols[c]):
            out[:, j] = fin[:, cols[c]].any(axis=1)
    return out


def ring_missing_share(observed_t: np.ndarray, data: RecoveryData) -> np.ndarray:
    """(T, n_dir) : part des tronçons cibles de chaque anneau sans observation, heure par heure."""
    return np.column_stack([1.0 - observed_t[:, data.ring_t_cols[d]].mean(axis=1) for d in data.directions])


def segment_week_features(k_all: np.ndarray, data: RecoveryData, depth: int, peak_hours: tuple[int, ...],
                          closed_t: np.ndarray | None = None) -> pd.DataFrame:
    """Une ligne par (semaine, tronçon cible) : couverture, interruptions, journées manquantes, voisinage."""
    kt = k_all[:, data.tcols]
    obs = np.isfinite(kt)
    miss = ~obs
    w_start, _ = data.week_bounds
    d_start, _ = data.day_bounds
    wk = data.week_of_row
    first_of_row = w_start[wk]
    expected = data.weeks["n_hours_expected"].to_numpy("float64")

    n_obs = np.add.reduceat(obs.astype(np.int32), w_start, axis=0)
    is_first = np.zeros(len(wk), bool)
    is_first[w_start] = True
    prev_miss = np.vstack([np.zeros((1, kt.shape[1]), bool), miss[:-1]])
    starts = miss & (is_first[:, None] | ~prev_miss)
    n_gaps = np.add.reduceat(starts.astype(np.int32), w_start, axis=0)
    run = run_length_in_blocks(miss, first_of_row)
    max_gap = np.maximum.reduceat(run, w_start, axis=0)

    day_obs = np.add.reduceat(obs.astype(np.int32), d_start, axis=0)
    day_rows = data.days["n_rows"].to_numpy()[:, None]
    full_day = day_obs == 0
    partial_day = (day_obs > 0) & (day_obs < day_rows)
    day_week_start = np.flatnonzero(np.r_[True, data.week_of_day[1:] != data.week_of_day[:-1]])
    n_full = np.add.reduceat(full_day.astype(np.int32), day_week_start, axis=0)
    n_partial = np.add.reduceat(partial_day.astype(np.int32), day_week_start, axis=0)
    full_run = run_length_in_blocks(full_day, day_week_start[data.week_of_day])
    max_full_run = np.maximum.reduceat(full_run, day_week_start, axis=0)

    nb_any = neighbour_any_observed(k_all, data, depth)
    miss_nb = np.add.reduceat((miss & nb_any).astype(np.int32), w_start, axis=0)
    share = ring_missing_share(obs, data)
    dir_idx = np.array([data.directions.index(d) for d in data.t_direction])
    simul = share[:, dir_idx]
    simul_sum = np.add.reduceat(np.where(miss, simul, 0.0), w_start, axis=0)
    peak = np.isin(data.hour, np.asarray(peak_hours))[:, None]
    weekend = (data.dow >= 5)[:, None]
    miss_peak = np.add.reduceat((miss & peak).astype(np.int32), w_start, axis=0)
    miss_we = np.add.reduceat((miss & weekend).astype(np.int32), w_start, axis=0)
    n_miss_grid = np.add.reduceat(miss.astype(np.int32), w_start, axis=0)

    n_w, n_s = n_obs.shape
    with np.errstate(invalid="ignore", divide="ignore"):
        frame = pd.DataFrame({
            "week_index": np.repeat(np.arange(n_w), n_s),
            "col_t": np.tile(np.arange(n_s), n_w),
            "iu_ac": np.tile(data.t_segments, n_w),
            "direction": np.tile(data.t_direction, n_w),
            "n_hours_expected": np.repeat(expected, n_s).astype(np.int32),
            "n_observed": n_obs.ravel(),
            "coverage": (n_obs / expected[:, None]).ravel(),
            "n_missing_h": (expected[:, None] - n_obs).ravel(),
            "n_gaps": n_gaps.ravel(),
            "max_gap_h": max_gap.ravel(),
            "n_full_missing_days": n_full.ravel(),
            "max_consecutive_full_days": max_full_run.ravel(),
            "n_partial_days": n_partial.ravel(),
            "spatial_availability": np.where(n_miss_grid > 0, miss_nb / np.maximum(n_miss_grid, 1), np.nan).ravel(),
            "ring_simultaneous_share": np.where(n_miss_grid > 0, simul_sum / np.maximum(n_miss_grid, 1),
                                                np.nan).ravel(),
            "missing_peak_share": np.where(n_miss_grid > 0, miss_peak / np.maximum(n_miss_grid, 1), np.nan).ravel(),
            "missing_weekend_share": np.where(n_miss_grid > 0, miss_we / np.maximum(n_miss_grid, 1), np.nan).ravel(),
        })
    if closed_t is not None:
        frame["n_closed_h"] = np.add.reduceat(closed_t.astype(np.int32), w_start, axis=0).ravel()
    return frame


def ring_week_features(k_all: np.ndarray, data: RecoveryData, min_spatial_coverage: float,
                       min_week_coverage: float) -> pd.DataFrame:
    """Une ligne par (semaine, anneau) : couvertures (définitions du pipeline) et simultanéité des pannes."""
    kt = k_all[:, data.tcols]
    obs = np.isfinite(kt)
    w_start, _ = data.week_bounds
    expected = data.weeks["n_hours_expected"].to_numpy("float64")
    share_miss = ring_missing_share(obs, data)
    both50 = np.add.reduceat((share_miss >= 0.5).all(axis=1).astype(np.int32), w_start)
    frames = []
    for i, d in enumerate(data.directions):
        cols = data.ring_t_cols[d]
        n_obs = np.add.reduceat(obs[:, cols].astype(np.int32), w_start, axis=0)
        seg_cov = n_obs / expected[:, None]
        sm = share_miss[:, i]
        hours_ok = np.add.reduceat((1.0 - sm >= min_spatial_coverage).astype(np.int32), w_start)
        frames.append(pd.DataFrame({
            "week_index": np.arange(len(expected)), "direction": d, "n_segments": len(cols),
            "n_hours_expected": expected.astype(np.int32),
            "cell_coverage": n_obs.sum(axis=1) / (expected * len(cols)),
            "temporal_coverage": hours_ok / expected,
            "share_segments_week_ok": (seg_cov >= min_week_coverage).mean(axis=1),
            "max_simultaneous_missing_share": np.maximum.reduceat(sm, w_start),
            "hours_missing_ge20pct": np.add.reduceat((sm >= 0.2).astype(np.int32), w_start),
            "hours_missing_ge50pct": np.add.reduceat((sm >= 0.5).astype(np.int32), w_start),
            "hours_missing_ge90pct": np.add.reduceat((sm >= 0.9).astype(np.int32), w_start),
            "hours_both_rings_ge50pct": both50,
        }))
    return pd.concat(frames, ignore_index=True)
