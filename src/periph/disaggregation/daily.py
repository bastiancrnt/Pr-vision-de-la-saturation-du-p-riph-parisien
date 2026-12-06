"""Coefficients journaliers : répartition du niveau hebdomadaire entre les jours de la semaine.

coefficient(unité, jour) = moyenne de k du jour / moyenne de k de la semaine ISO (même unité, observations
réelles, jours et semaines suffisamment couverts). Estimation par repli hiérarchique (`hierarchy`) sur les
seules données autorisées (avant la date limite de la prévision initiale).

Normalisation (conservation exacte du niveau hebdomadaire) : pour chaque unité et semaine,
    sum_j n_j * c_j / sum_j n_j = 1,
où n_j est le nombre d'heures locales du jour (23, 24 ou 25). Comme la moyenne hebdomadaire d'une unité est
la moyenne de ses cellules (heures), un jour pèse proportionnellement à son nombre d'heures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.config import HierarchyConfig
from periph.disaggregation.hierarchy import HierarchicalTable, fit_hierarchy, lookup

DAY_KEYS = ["day_type", "dow", "is_holiday", "is_bridge_day", "is_school_bridge", "is_vacation_day",
            "vacation_week_category", "month", "season"]


def unit_keys(frame: pd.DataFrame, approach: str) -> pd.DataFrame:
    """Ajoute `iu_ac` (entier) pour l'approche par tronçon : clé utilisable dans les niveaux de repli."""
    if approach == "segment":
        frame = frame.assign(iu_ac=frame["unit_id"].astype(np.int64))
    return frame


def daily_coefficient_rows(daily_units: pd.DataFrame, weekly_units: pd.DataFrame, day_attrs: pd.DataFrame,
                           approach: str) -> pd.DataFrame:
    """Une ligne par (unité, jour) utilisable : coefficient observé et attributs du jour."""
    d = daily_units.loc[daily_units["is_usable"], ["unit_id", "direction", "date", "week_start",
                                                   "k_mean_observed"]]
    w = weekly_units.loc[weekly_units["is_usable"] & (weekly_units["k_mean_observed"] > 0),
                         ["unit_id", "week_start", "k_mean_observed"]].rename(columns={"k_mean_observed": "k_week"})
    m = d.merge(w, on=["unit_id", "week_start"], how="inner")
    m["coef"] = m["k_mean_observed"] / m["k_week"]
    m = m.merge(day_attrs[["date", "iso_year"] + DAY_KEYS], on="date", how="left")
    return unit_keys(m, approach)


def fit_daily_coefficients(rows: pd.DataFrame, cfg: HierarchyConfig) -> HierarchicalTable:
    return fit_hierarchy(rows, "coef", cfg.levels, None, cfg.aggregate, cfg.min_count)


def week_blocks(week_start: pd.Series | np.ndarray) -> np.ndarray:
    """Indice de semaine (0..) de jours triés."""
    ws = pd.DatetimeIndex(week_start)
    return np.r_[0, np.cumsum(ws[1:] != ws[:-1])].astype(np.int64)


def normalize_by_week(coef: np.ndarray, n_hours: np.ndarray, week_of_day: np.ndarray) -> np.ndarray:
    """Normalise (D, U) pour que la moyenne pondérée par les heures vaille 1 dans chaque semaine."""
    n = n_hours.astype("float64")[:, None]
    num = np.zeros((week_of_day.max() + 1, coef.shape[1]))
    den = np.zeros_like(num)
    np.add.at(num, week_of_day, n * coef)
    np.add.at(den, week_of_day, np.broadcast_to(n, coef.shape))
    return coef * (den / num)[week_of_day]


def daily_coefficients(table: HierarchicalTable, units: list[tuple[str, str]], target_days: pd.DataFrame,
                       approach: str) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients normalisés (D, U) des jours cibles (triés) et niveau de repli retenu."""
    n_d, n_u = len(target_days), len(units)
    q = pd.concat([target_days[DAY_KEYS].reset_index(drop=True)] * n_u, ignore_index=True)
    q["unit_id"] = np.repeat([u for u, _ in units], n_d)
    q["direction"] = np.repeat([d for _, d in units], n_d)
    q = unit_keys(q, approach)
    values, level = lookup(table, q)
    coef = values.reshape(n_u, n_d).T
    level = level.reshape(n_u, n_d).T
    coef = np.where(np.isfinite(coef) & (coef > 0), coef, 1.0)
    coef = normalize_by_week(coef, target_days["n_hours"].to_numpy(), week_blocks(target_days["week_start"]))
    return coef, level
