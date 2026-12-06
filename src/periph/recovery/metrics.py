"""Métriques (sections 9-10) et sélection des variantes sur la seule période de développement.

Erreurs en points de taux d'occupation. Erreur = estimation - vérité (biais > 0 : surestimation).
- `all_cases` : tous les cas ; une estimation absente (aucune cellule exploitable) compte comme échec et
  n'entre pas dans l'erreur, le taux d'échec est publié à côté ;
- `common_set` : cas où TOUTES les méthodes comparées produisent une estimation (comparaison appariée).
Le taux de réussite moyen (`success_rate`) mesure la part de cellules masquées réellement reconstruites ;
les cellules non reconstruites sont traitées comme en M0 (aucune méthode n'est jugée sur les seuls cas faciles).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CASE_KEYS = ["stage", "framework", "case_id", "level", "unit"]
MAX_GAP_BINS = [-1, 0, 1, 3, 6, 12, 24, 48, 72, 168, 10_000]
MISSING_H_BINS = [-1, 0, 6, 12, 17, 24, 36, 48, 72, 96, 120, 10_000]
SHARE_BINS = [-0.001, 0.25, 0.5, 0.75, 0.99, 1.0]
CONGESTION_BINS = [0.0, 15.0, 30.0, 50.0, 100.0]
CONGESTION_LABELS = ["fluide", "pre_sature", "sature", "bloque"]


def error_stats(err: pd.Series) -> pd.Series:
    e = err.dropna().to_numpy(dtype="float64")
    if not len(e):
        return pd.Series({"n": 0, "mae": np.nan, "rmse": np.nan, "bias": np.nan, "median_ae": np.nan,
                          "p90_ae": np.nan, "p95_ae": np.nan})
    a = np.abs(e)
    return pd.Series({"n": len(e), "mae": a.mean(), "rmse": np.sqrt((e ** 2).mean()), "bias": e.mean(),
                      "median_ae": np.median(a), "p90_ae": np.quantile(a, 0.9), "p95_ae": np.quantile(a, 0.95)})


def mark_common_set(weekly: pd.DataFrame) -> pd.DataFrame:
    ok = weekly.assign(_ok=weekly["estimate"].notna()).groupby(CASE_KEYS)["_ok"].transform("all")
    return weekly.assign(in_common_set=ok)


def weekly_metrics(weekly: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Métriques de la moyenne hebdomadaire, ensemble complet et ensemble commun."""
    frames = []
    for scope, f in (("all_cases", weekly), ("common_set", weekly[weekly["in_common_set"]])):
        if f.empty:
            continue
        g = f.groupby(by, observed=True)
        m = g["error"].apply(error_stats).unstack()
        m["n_cases"] = g.size()
        m["failure_rate"] = g["estimate"].apply(lambda s: s.isna().mean())
        m["mean_success_rate"] = g["success_rate"].mean()
        m["mae_m0_same_cases"] = g["m0_error"].apply(lambda s: s.abs().mean())
        m["mae_gain_vs_m0"] = 1 - m["mae"] / m["mae_m0_same_cases"]
        frames.append(m.reset_index().assign(scope=scope))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def daily_metrics(daily: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    if daily.empty:
        return pd.DataFrame()
    g = daily.groupby(by, observed=True)
    m = g["error"].apply(error_stats).unstack()
    m["failure_rate"] = g["estimate"].apply(lambda s: s.isna().mean())
    return m.reset_index()


def hourly_metrics(hourly: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    if hourly.empty:
        return pd.DataFrame()
    s = hourly.groupby(by, observed=True)[["n_masked", "n_ok", "sum_err", "sum_abs", "sum_sq"]].sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame({"n_masked_cells": s["n_masked"], "success_rate": s["n_ok"] / s["n_masked"],
                            "mae": s["sum_abs"] / s["n_ok"], "rmse": np.sqrt(s["sum_sq"] / s["n_ok"]),
                            "bias": s["sum_err"] / s["n_ok"],
                            "share_still_missing": 1 - s["n_ok"] / s["n_masked"]})
    return out.reset_index()


def add_condition_bins(weekly: pd.DataFrame) -> pd.DataFrame:
    """Classes des conditions d'interruption et de contexte (analyse conditionnelle)."""
    w = weekly.copy()
    w["max_gap_bin"] = pd.cut(w["max_gap_h"], MAX_GAP_BINS) if "max_gap_h" in w else np.nan
    w["missing_h_bin"] = pd.cut(w["n_missing_h"], MISSING_H_BINS) if "n_missing_h" in w else np.nan
    w["spatial_availability_bin"] = pd.cut(w["spatial_availability"], SHARE_BINS) if "spatial_availability" in w else np.nan
    w["simultaneous_share_bin"] = pd.cut(w["ring_simultaneous_share"], SHARE_BINS) if "ring_simultaneous_share" in w else np.nan
    w["weekend_share_bin"] = pd.cut(w["missing_weekend_share"], SHARE_BINS) if "missing_weekend_share" in w else np.nan
    w["congestion_class"] = pd.cut(w["truth"], CONGESTION_BINS, labels=CONGESTION_LABELS, include_lowest=True)
    w["has_holiday"] = w["n_holidays"].fillna(0) > 0
    w["n_full_missing_days_cl"] = w["n_full_missing_days"].clip(upper=4) if "n_full_missing_days" in w else np.nan
    return w


CONDITIONS = ["max_gap_bin", "missing_h_bin", "n_full_missing_days_cl", "spatial_availability_bin",
              "simultaneous_share_bin", "weekend_share_bin", "vacation_week_category", "has_holiday",
              "congestion_class", "direction", "iso_year"]


def conditional_tables(weekly: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """MAE hebdomadaire par condition (tronçons, cadre historique), méthodes sélectionnées."""
    w = add_condition_bins(weekly[(weekly["level"] == "segment") & (weekly["framework"] == "historical")
                                  & weekly["method"].isin(methods)])
    frames = []
    for c in CONDITIONS:
        if c not in w or w[c].isna().all():
            continue
        m = weekly_metrics(w.assign(_c=w[c].astype(str)), ["period", "_c", "method"])
        frames.append(m[m["scope"] == "all_cases"].rename(columns={"_c": "condition_value"}).assign(condition=c))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def best_by(metrics: pd.DataFrame, keys: list[str], metric: str = "mae") -> pd.DataFrame:
    """Meilleure méthode (plus petite métrique) pour chaque combinaison de clés."""
    m = metrics.dropna(subset=[metric])
    return m.loc[m.groupby(keys)[metric].idxmin()].reset_index(drop=True)


def rank_methods(weekly: pd.DataFrame, families: set[str], method_prefix: tuple[str, ...]) -> pd.DataFrame:
    """Classement par MAE hebdomadaire : développement, cadre historique, tronçons, familles données."""
    w = weekly[(weekly["period"] == "dev") & (weekly["framework"] == "historical") & (weekly["level"] == "segment")
               & weekly["family"].isin(families) & weekly["method"].str.startswith(method_prefix)]
    if w.empty:
        return pd.DataFrame(columns=["method", "mae", "n", "mean_success_rate"])
    g = w.groupby("method")
    out = pd.DataFrame({"mae": g["error"].apply(lambda s: s.abs().mean()), "n": g.size(),
                        "mean_success_rate": g["success_rate"].mean()}).reset_index()
    return out.sort_values("mae").reset_index(drop=True)
