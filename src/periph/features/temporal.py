"""Variables temporelles propres au tronçon, calculées sur matrices (temps x tronçon).

Toutes les fonctions renvoient une matrice indexée par l'instant d'ANCRAGE a : la valeur en ligne a ne
dépend que de lignes <= a. Le passage à la cible (t = a + h) est fait par `periph.modeling.dataset`.
Exception : les retards saisonniers, définis relativement à la cible (même heure la veille ou la
semaine précédente) et ramenés avant l'ancre quand l'horizon l'exige (voir `seasonal_offset`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.features.catalog import Availability, FeatureSpec


def lag_rows(x: np.ndarray, j: int) -> np.ndarray:
    """y[a] = x[a - j] (j >= 0)."""
    if j < 0:
        raise ValueError("Un retard négatif utiliserait le futur")
    if j == 0:
        return x.copy()
    out = np.full_like(x, np.nan)
    out[j:] = x[:-j]
    return out


def rolling_stat(x: np.ndarray, window: int, stat: str, min_fraction: float = 0.5) -> np.ndarray:
    """Statistique sur [a - window + 1, a] (valeurs finies), NaN si moins de `min_fraction` de valeurs."""
    min_periods = max(1, int(np.ceil(window * min_fraction)))
    if stat in {"mean", "std"}:
        finite = np.isfinite(x)
        x0 = np.where(finite, x, 0.0).astype("float64")
        zeros = np.zeros((1, x.shape[1]))
        cs = np.vstack([zeros, np.cumsum(x0, axis=0)])
        cs2 = np.vstack([zeros, np.cumsum(x0 * x0, axis=0)])
        cn = np.vstack([zeros, np.cumsum(finite, axis=0)])
        hi = np.arange(1, x.shape[0] + 1)
        lo = np.maximum(hi - window, 0)
        n = cn[hi] - cn[lo]
        s = cs[hi] - cs[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = s / n
            if stat == "mean":
                out = mean
            else:
                var = (cs2[hi] - cs2[lo] - n * mean * mean) / (n - 1)
                out = np.sqrt(np.maximum(var, 0.0))
        out[n < max(min_periods, 2 if stat == "std" else 1)] = np.nan
        return out.astype(np.float32)
    if stat in {"min", "max", "median"}:
        roll = pd.DataFrame(x).rolling(window, min_periods=min_periods)
        return getattr(roll, stat)().to_numpy(dtype=np.float32)
    raise ValueError(f"Statistique glissante inconnue : {stat}")


def change(x: np.ndarray, j: int) -> np.ndarray:
    """x[a] - x[a - j]."""
    return (x - lag_rows(x, j)).astype(np.float32)


def hours_since_valid(valid: np.ndarray) -> np.ndarray:
    """Heures écoulées depuis la dernière valeur valide <= a (0 si valide en a, NaN si jamais)."""
    idx = np.where(valid, np.arange(valid.shape[0])[:, None], -1)
    last = np.maximum.accumulate(idx, axis=0)
    out = (np.arange(valid.shape[0])[:, None] - last).astype(np.float32)
    out[last < 0] = np.nan
    return out


def seasonal_offset(horizon_h: np.ndarray, period_h: int) -> np.ndarray:
    """Décalage m = P * ceil(h / P) : t - m est la même heure de la période la plus récente <= ancre."""
    return period_h * np.ceil(horizon_h / period_h).astype(np.int64)


def anchor_feature_specs(lags: list[int], windows: list[int], stats: list[str],
                         changes: list[int]) -> list[tuple[FeatureSpec, callable]]:
    """Variables ancrées : (description, fonction x -> matrice)."""
    out = []
    for j in lags:
        out.append((FeatureSpec(f"k_lag_a{j}", "temporal", Availability.OBSERVED_AT_ANCHOR,
                                f"k observé {j} h avant l'ancre", -j, j),
                    lambda x, j=j: lag_rows(x, j)))
    for w in windows:
        for st in stats:
            out.append((FeatureSpec(f"k_roll_{st}_{w}h", "temporal", Availability.OBSERVED_AT_ANCHOR,
                                    f"{st} de k sur les {w} h se terminant à l'ancre", 0, w - 1),
                        lambda x, w=w, st=st: rolling_stat(x, w, st)))
    for j in changes:
        out.append((FeatureSpec(f"k_change_{j}h", "temporal", Availability.OBSERVED_AT_ANCHOR,
                                f"k(ancre) - k(ancre - {j} h)", 0, j),
                    lambda x, j=j: change(x, j)))
    return out
