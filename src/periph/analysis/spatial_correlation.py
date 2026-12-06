"""Corrélations de k entre tronçons d'un même anneau (jamais entre PI et PE).

Distingue corrélation brute et résiduelle (écart au profil tronçon x jour x heure) : deux tronçons
partageant le même cycle journalier sont très corrélés en brut sans qu'il y ait propagation ; la
corrélation résiduelle isole la co-variation au-delà du cycle commun. Les corrélations décalées
k_i(t) / k_j(t + lag) sont calculées sur la grille horaire réelle (une heure absente reste absente).

Les entrées doivent être restreintes à la période autorisée (préparation) par l'appelant.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PAIR_CHUNK = 64


def pearson_columnwise(a: np.ndarray, b: np.ndarray, min_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Pearson colonne à colonne sur les lignes où a et b sont toutes deux finies."""
    m = np.isfinite(a) & np.isfinite(b)
    n = m.sum(axis=0)
    a0, b0 = np.where(m, a, 0.0).astype("float64"), np.where(m, b, 0.0).astype("float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        sa, sb = a0.sum(0), b0.sum(0)
        cov = (a0 * b0).sum(0) - sa * sb / n
        va = (a0 * a0).sum(0) - sa * sa / n
        vb = (b0 * b0).sum(0) - sb * sb / n
        r = cov / np.sqrt(va * vb)
    r[(n < min_n) | ~np.isfinite(r)] = np.nan
    return r, n


def shift_rows(x: np.ndarray, lag: int) -> np.ndarray:
    """y[t] = x[t + lag] (NaN hors bornes)."""
    out = np.full_like(x, np.nan)
    if lag > 0:
        out[:-lag] = x[lag:]
    elif lag < 0:
        out[-lag:] = x[:lag]
    else:
        out[:] = x
    return out


def lagged_pair_correlations(raw: np.ndarray, resid: np.ndarray, segments: np.ndarray, neighbours: pd.DataFrame,
                             lags: list[int], max_distance: int, min_n: int) -> pd.DataFrame:
    """Corrélations par paire orientée (i, j) du même anneau, distance signée et décalage.

    `neighbours` : table de la topologie (iu_ac, neighbour_iu_ac, signed_distance, direction).
    signed_distance > 0 : j est en aval de i ; lag > 0 : j est observé après i.
    """
    nb = neighbours[neighbours["signed_distance"].abs() <= max_distance]
    col_of = {int(s): c for c, s in enumerate(segments)}
    nb = nb[nb["iu_ac"].isin(col_of) & nb["neighbour_iu_ac"].isin(col_of)]
    ia = nb["iu_ac"].map(col_of).to_numpy()
    ja = nb["neighbour_iu_ac"].map(col_of).to_numpy()
    frames = []
    for kind, mat in (("raw", raw), ("residual", resid)):
        for lag in lags:
            shifted = shift_rows(mat, lag)
            r_all, n_all = np.empty(len(ia)), np.empty(len(ia))
            for s in range(0, len(ia), PAIR_CHUNK):
                sl = slice(s, s + PAIR_CHUNK)
                r_all[sl], n_all[sl] = pearson_columnwise(mat[:, ia[sl]], shifted[:, ja[sl]], min_n)
            frames.append(pd.DataFrame({
                "direction": nb["direction"].to_numpy(), "kind": kind, "lag_h": lag,
                "iu_ac_i": nb["iu_ac"].to_numpy(), "iu_ac_j": nb["neighbour_iu_ac"].to_numpy(),
                "signed_distance": nb["signed_distance"].to_numpy(),
                "correlation": r_all, "n_common_hours": n_all.astype(np.int64)}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summarize_by_distance(pairs: pd.DataFrame) -> pd.DataFrame:
    """Moyenne, médiane et quantiles des corrélations par sens, type, distance signée et décalage."""
    g = pairs.groupby(["direction", "kind", "signed_distance", "lag_h"])["correlation"]
    out = g.agg(n_pairs="count", mean="mean", median="median",
                p10=lambda s: s.quantile(0.10), p90=lambda s: s.quantile(0.90)).reset_index()
    return out


def suggest_neighbour_depth(summary: pd.DataFrame, min_residual_corr: float) -> dict[str, int]:
    """Plus grande distance |d| telle que la corrélation résiduelle contemporaine moyenne
    (amont et aval) reste >= seuil, par sens. Indicatif : la décision reste dans la configuration."""
    out = {}
    s = summary[(summary["kind"] == "residual") & (summary["lag_h"] == 0)].copy()
    s["abs_d"] = s["signed_distance"].abs()
    for direction, g in s.groupby("direction"):
        m = g.groupby("abs_d")["mean"].min().sort_index()
        ok = m[m >= min_residual_corr]
        depth = 0
        for d in m.index:
            if d in ok.index and d == depth + 1:
                depth = int(d)
        out[str(direction)] = depth
    return out
