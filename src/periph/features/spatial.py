"""Variables spatiales : voisins amont/aval, agrégats locaux et indicateurs d'anneau.

Le module consomme la topologie (`periph.topology`) sans reconstruire le réseau. Comme les variables
temporelles, chaque matrice est indexée par l'instant d'ancrage et n'utilise que des lignes <= ancre.
Distance signée : d > 0 = voisin en aval, d < 0 = voisin en amont.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.features.catalog import Availability, FeatureSpec
from periph.features.temporal import lag_rows
from periph.topology import neighbour_column_at, neighbour_columns, neighbour_mean


def neighbour_values(x: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Valeur du voisin désigné pour chaque colonne (NaN si pas de voisin)."""
    out = x[:, np.maximum(cols, 0)].copy()
    out[:, cols < 0] = np.nan
    return out


def ring_statistics(x: np.ndarray, ring_of_column: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Moyenne de k et part des tronçons à k >= seuil sur l'anneau de chaque colonne, ligne par ligne."""
    mean = np.full(x.shape, np.nan, dtype=np.float32)
    share = np.full(x.shape, np.nan, dtype=np.float32)
    for ring in np.unique(ring_of_column):
        cols = np.flatnonzero(ring_of_column == ring)
        sub = x[:, cols]
        n = np.isfinite(sub).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.where(n > 0, np.nansum(sub, axis=1) / np.maximum(n, 1), np.nan)
            sh = np.where(n > 0, (sub >= threshold).sum(axis=1) / np.maximum(n, 1), np.nan)
        mean[:, cols] = m[:, None]
        share[:, cols] = sh[:, None]
    return mean, share


def spatial_feature_specs(segments: np.ndarray, neighbours_table: pd.DataFrame, ring_of_column: np.ndarray,
                          max_distance: int, lags: list[int], ring_aggregates: bool,
                          threshold: float) -> list[tuple[FeatureSpec, callable]]:
    """Variables spatiales ancrées : (description, fonction x -> matrice)."""
    out = []
    upstream = neighbour_columns(segments, neighbours_table, range(-max_distance, 0))
    downstream = neighbour_columns(segments, neighbours_table, range(1, max_distance + 1))
    for lag in lags:
        for d in [d for d in range(-max_distance, max_distance + 1) if d != 0]:
            cols = neighbour_column_at(segments, neighbours_table, d)
            side = "aval" if d > 0 else "amont"
            out.append((FeatureSpec(f"nb_d{d:+d}_lag{lag}", "spatial", Availability.OBSERVED_AT_ANCHOR,
                                    f"k du voisin à {abs(d)} tronçon(s) en {side}, {lag} h avant l'ancre", -lag, lag),
                        lambda x, cols=cols, lag=lag: neighbour_values(lag_rows(x, lag), cols)))
        out.append((FeatureSpec(f"nb_upstream_mean_lag{lag}", "spatial", Availability.OBSERVED_AT_ANCHOR,
                                f"moyenne de k des {max_distance} voisins amont, {lag} h avant l'ancre", -lag, lag),
                    lambda x, lag=lag: neighbour_mean(lag_rows(x, lag), upstream)))
        out.append((FeatureSpec(f"nb_downstream_mean_lag{lag}", "spatial", Availability.OBSERVED_AT_ANCHOR,
                                f"moyenne de k des {max_distance} voisins aval, {lag} h avant l'ancre", -lag, lag),
                    lambda x, lag=lag: neighbour_mean(lag_rows(x, lag), downstream)))
    out.append((FeatureSpec("nb_downstream_minus_upstream", "spatial", Availability.OBSERVED_AT_ANCHOR,
                            "écart de congestion aval - amont à l'ancre", 0),
                lambda x: neighbour_mean(x, downstream) - neighbour_mean(x, upstream)))
    out.append((FeatureSpec("self_minus_upstream", "spatial", Availability.OBSERVED_AT_ANCHOR,
                            "k du tronçon - moyenne amont à l'ancre", 0),
                lambda x: x - neighbour_mean(x, upstream)))
    if ring_aggregates:
        out.append((FeatureSpec("ring_mean_k", "spatial", Availability.OBSERVED_AT_ANCHOR,
                                "moyenne de k sur l'anneau à l'ancre", 0),
                    lambda x: ring_statistics(x, ring_of_column, threshold)[0]))
        out.append((FeatureSpec("ring_congested_share", "spatial", Availability.OBSERVED_AT_ANCHOR,
                                f"part des tronçons de l'anneau à k >= {threshold} à l'ancre", 0),
                    lambda x: ring_statistics(x, ring_of_column, threshold)[1]))
    return out
