"""Désagrégation spatiale (approche par cercle) : répartition du niveau journalier d'un cercle entre ses tronçons.

part(tronçon, jour) = moyenne journalière du tronçon / moyenne journalière du cercle (observations réelles,
jours suffisamment couverts pour le tronçon et le cercle), estimée par repli hiérarchique.

Pondération (D20) : le niveau d'un cercle est la moyenne ÉQUIPONDÉRÉE de ses tronçons sélectionnés (moyenne
des cellules). Les parts sont donc normalisées pour chaque (cercle, jour) : moyenne des parts des tronçons
du cercle = 1. Ce n'est pas une somme de volumes : k est un taux. Une corrélation entre tronçons n'est pas
une relation causale ; les parts décrivent seulement le niveau relatif habituel de chaque tronçon.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.config import HierarchyConfig
from periph.disaggregation.daily import DAY_KEYS
from periph.disaggregation.hierarchy import HierarchicalTable, fit_hierarchy, lookup


def spatial_share_rows(daily_segments: pd.DataFrame, daily_rings: pd.DataFrame, day_attrs: pd.DataFrame
                       ) -> pd.DataFrame:
    """Une ligne par (tronçon, jour) utilisable : part observée et attributs du jour."""
    s = daily_segments.loc[daily_segments["is_usable"], ["unit_id", "direction", "date", "k_mean_observed"]]
    r = daily_rings.loc[daily_rings["is_usable"] & (daily_rings["k_mean_observed"] > 0),
                        ["direction", "date", "k_mean_observed"]].rename(columns={"k_mean_observed": "k_ring"})
    m = s.merge(r, on=["direction", "date"], how="inner")
    m["share"] = m["k_mean_observed"] / m["k_ring"]
    m["iu_ac"] = m["unit_id"].astype(np.int64)
    return m.merge(day_attrs[["date", "iso_year"] + DAY_KEYS], on="date", how="left")


def fit_spatial_shares(rows: pd.DataFrame, cfg: HierarchyConfig) -> HierarchicalTable:
    return fit_hierarchy(rows, "share", cfg.levels, None, cfg.aggregate, cfg.min_count)


def spatial_shares(table: HierarchicalTable, segments: np.ndarray, directions: np.ndarray,
                   target_days: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Parts normalisées (D, S) : moyenne sur les tronçons de chaque cercle = 1 pour chaque jour."""
    n_d, n_s = len(target_days), len(segments)
    q = pd.concat([target_days[DAY_KEYS].reset_index(drop=True)] * n_s, ignore_index=True)
    q["iu_ac"] = np.repeat(np.asarray(segments, dtype=np.int64), n_d)
    q["direction"] = np.repeat(directions, n_d)
    values, level = lookup(table, q)
    share = values.reshape(n_s, n_d).T
    share = np.where(np.isfinite(share) & (share > 0), share, 1.0)
    for d in np.unique(directions):
        cols = directions == d
        share[:, cols] /= share[:, cols].mean(axis=1, keepdims=True)
    return share, level.reshape(n_s, n_d).T
