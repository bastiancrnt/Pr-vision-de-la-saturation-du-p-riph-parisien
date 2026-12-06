"""Profils horaires : répartition du niveau journalier d'un tronçon entre ses heures.

coefficient(tronçon, jour, heure) = k horaire observé / moyenne de k du jour (jours suffisamment couverts,
observations réelles). L'heure est l'heure locale du DÉBUT de l'intervalle (D16). Changements d'heure : la
journée de 23 h n'a pas d'heure 2 ; celle de 25 h a deux heures 2 (été puis hiver) qui reçoivent le même
coefficient ; la normalisation porte sur les heures réelles du jour.

Profils estimés par repli hiérarchique (un profil complet de 24 heures par niveau, jamais un mélange de
niveaux), puis normalisés pour chaque (tronçon, jour) : moyenne des coefficients sur les heures du jour = 1,
ce qui conserve exactement le niveau journalier.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.config import HierarchyConfig
from periph.disaggregation.daily import DAY_KEYS
from periph.disaggregation.hierarchy import HierarchicalTable, fit_hierarchy, lookup
from periph.weekly.aggregation import CellData, TimeIndex, block_sums


def hourly_coefficient_rows(cells: CellData, tindex: TimeIndex, day_allowed: np.ndarray, min_day_coverage: float,
                            day_keys: list[str]) -> pd.DataFrame:
    """Une ligne par cellule observée d'un jour autorisé et suffisamment couvert."""
    valid = np.isfinite(cells.k_obs)
    s, n = block_sums(cells.k_obs, valid, tindex.day_starts)
    expected = tindex.days["n_hours"].to_numpy("float64")[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        day_mean = np.where(n > 0, s / n, np.nan)
        ok_day = (n / expected >= min_day_coverage) & (day_mean > 0) & day_allowed[:, None]
        row_day = tindex.day_of_row
        mask = valid & ok_day[row_day]
        r, c = np.nonzero(mask)
        coef = (cells.k_obs[r, c] / day_mean[row_day[r], c]).astype("float32")
    d = row_day[r]
    out = pd.DataFrame({"iu_ac": cells.segments[c].astype(np.int64),
                        "direction": pd.Categorical(cells.directions[c]),
                        "hour": cells.grid.hour_local[r], "coef": coef})
    days = tindex.days
    for k in sorted(set(day_keys) | {"iso_year"}):
        out[k] = days[k].to_numpy()[d] if not isinstance(days[k].dtype, pd.CategoricalDtype) else \
            pd.Categorical.from_codes(days[k].cat.codes.to_numpy()[d], categories=days[k].cat.categories)
    return out


def fit_hourly_profiles(rows: pd.DataFrame, cfg: HierarchyConfig) -> HierarchicalTable:
    return fit_hierarchy(rows, "coef", cfg.levels, ["hour"], cfg.aggregate, cfg.min_count)


def hourly_coefficients(table: HierarchicalTable, cells: CellData, tindex: TimeIndex, rows: slice
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients normalisés (T_y, S) des lignes `rows` (jours complets) et niveau retenu (D_y, S)."""
    r0, r1 = rows.start, rows.stop
    row_day = tindex.day_of_row[r0:r1]
    d0 = row_day[0]
    days = tindex.days.iloc[d0:row_day[-1] + 1].reset_index(drop=True)
    n_d, n_s = len(days), len(cells.segments)
    q = pd.concat([days[DAY_KEYS]] * n_s, ignore_index=True)
    q["iu_ac"] = np.repeat(cells.segments.astype(np.int64), n_d)
    q["direction"] = np.repeat(cells.directions, n_d)
    values, level = lookup(table, q)                       # (S * D, H)
    hours = np.asarray(table.extra_values)
    hpos = np.full(24, -1)
    hpos[hours.astype(int)] = np.arange(len(hours))
    prof = values.reshape(n_s, n_d, len(hours))
    h = cells.grid.hour_local[r0:r1]
    rel_day = row_day - d0
    coef = prof[:, rel_day, np.maximum(hpos[h], 0)].T          # (T_y, S)
    coef = np.where((hpos[h] >= 0)[:, None] & np.isfinite(coef) & (coef >= 0), coef, 1.0)
    starts = tindex.day_starts[d0:row_day[-1] + 1] - r0
    sums = np.add.reduceat(coef, starts, axis=0)
    counts = np.diff(np.r_[starts, r1 - r0])[:, None]
    coef = coef / (sums / counts)[rel_day]
    return coef, level.reshape(n_s, n_d).T
