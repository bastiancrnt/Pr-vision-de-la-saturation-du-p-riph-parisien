"""Métriques de prévision, indépendantes des modèles.

Les prévisions sont évaluées sur des lignes à cible OBSERVÉE uniquement (jamais reconstruite) et,
pour comparer des modèles, sur le même ensemble de lignes (`in_common_set`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """n, MAE, RMSE, biais moyen (prévu - observé) et R² sur les paires finies."""
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y, p = y_true[ok].astype("float64"), y_pred[ok].astype("float64")
    n = int(ok.sum())
    if n == 0:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "bias": np.nan, "r2": np.nan}
    err = p - y
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"n": n, "mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
            "bias": float(err.mean()), "r2": float(1 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else np.nan}


def congestion_class(k: np.ndarray, bins: list[float], labels: list[str]) -> pd.Categorical:
    """Classe de congestion (D4) : intervalles [b_i, b_i+1), dernière borne incluse (k = 100 -> dernière classe)."""
    k = np.asarray(k, dtype="float64")
    idx = np.searchsorted(np.asarray(bins, dtype="float64"), k, side="right") - 1
    idx = np.where(k == bins[-1], len(labels) - 1, idx)
    idx = np.where(np.isfinite(k) & (idx >= 0) & (idx < len(labels)), idx, -1)
    return pd.Categorical.from_codes(idx, categories=labels)


def metrics_table(pred: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    """Métriques par groupe (`by` inclut en général scenario, fold, model)."""
    def agg(g: pd.DataFrame) -> pd.Series:
        m = regression_metrics(g["y_true"].to_numpy(), g["y_pred"].to_numpy())
        return pd.Series({"n": m["n"], **{k: m[k] for k in metrics}})
    out = pred.groupby(by, observed=True)[["y_true", "y_pred"]].apply(agg).reset_index()
    out["n"] = out["n"].astype(int)
    return out


def skill_vs_reference(table: pd.DataFrame, keys: list[str], reference: str, metric: str = "mae") -> pd.DataFrame:
    """Gain relatif 1 - metric(modèle) / metric(référence), à clés identiques."""
    ref = table[table["model"] == reference].set_index(keys)[metric].rename(f"{metric}_reference")
    out = table.join(ref, on=keys)
    out[f"skill_{metric}"] = 1 - out[metric] / out[f"{metric}_reference"]
    return out
