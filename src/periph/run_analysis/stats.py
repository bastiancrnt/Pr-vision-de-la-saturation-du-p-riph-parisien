"""Statistiques d'erreur partagées par les analyses : métriques, comparaisons appariées, intervalles bootstrap.

Toutes les erreurs sont en points de k (taux d'occupation, %), erreur = prévision − réel.
Comparaisons appariées : deux prévisions évaluées sur exactement les mêmes lignes (unité, semaine cible,
date d'émission) ; différence de MAE = MAE(2) − MAE(1) (négative : 2 meilleure). Intervalle de confiance à 95 %
par bootstrap en grappes de semaines cibles (les erreurs d'une même semaine, entre unités et émissions, sont
corrélées) : ce n'est pas un test de significativité multiple, seulement un ordre de grandeur de l'incertitude.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

N_BOOT = 400
SEED = 20240101


def metrics(df: pd.DataFrame, by: list[str], err: str = "err", quantiles: bool = True) -> pd.DataFrame:
    """n, MAE, RMSE, biais, écart-type, médiane et quantiles P90 / P95 de l'erreur absolue, par groupe."""
    f = df[by + [err]].copy()
    f["_abs"] = f[err].abs()
    f["_sq"] = f[err].astype("float64") ** 2
    g = f.groupby(by, observed=True, dropna=False, sort=True)
    out = g.agg(n=(err, "size"), mae=("_abs", "mean"), rmse=("_sq", "mean"), bias=(err, "mean"),
                std=(err, "std")).reset_index()
    out["rmse"] = np.sqrt(out["rmse"])
    if quantiles and len(f):
        q = g["_abs"].quantile([0.5, 0.9, 0.95]).unstack()
        q.columns = ["median_ae", "p90_ae", "p95_ae"]
        out = out.merge(q.reset_index(), on=by, how="left")
    return out


def overall(err: np.ndarray) -> dict:
    e = np.asarray(err, dtype="float64")
    e = e[np.isfinite(e)]
    if not len(e):
        return {"n": 0}
    a = np.abs(e)
    return {"n": len(e), "mae": a.mean(), "rmse": float(np.sqrt((e ** 2).mean())), "bias": e.mean(),
            "std": e.std(ddof=1) if len(e) > 1 else np.nan, "median_ae": float(np.median(a)),
            "p90_ae": float(np.quantile(a, 0.9)), "p95_ae": float(np.quantile(a, 0.95))}


def cluster_ci(values: np.ndarray, clusters: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED,
               weights: np.ndarray | None = None) -> tuple[float, float]:
    """IC 95 % de la moyenne de `values` par bootstrap en grappes (`clusters`)."""
    v = np.asarray(values, dtype="float64")
    if len(v) < 2:
        return np.nan, np.nan
    codes, uniq = pd.factorize(clusters)
    nc = len(uniq)
    if nc < 2:
        return np.nan, np.nan
    s = np.bincount(codes, v, minlength=nc)
    n = np.bincount(codes, minlength=nc).astype("float64")
    rng = np.random.default_rng(seed)
    w = rng.multinomial(nc, np.full(nc, 1 / nc), size=n_boot).astype("float64")
    est = (w @ s) / (w @ n)
    return float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))


def paired(df: pd.DataFrame, e1: str, e2: str, by: list[str], cluster: str = "target_start",
           ci: bool = True) -> pd.DataFrame:
    """Comparaison appariée de deux erreurs sur les mêmes lignes (lignes où les deux sont finies)."""
    f = df[np.isfinite(df[e1]) & np.isfinite(df[e2])]
    rows = []
    groups = f.groupby(by, observed=True, sort=True) if by else [((), f)]
    for key, g in groups:
        a1, a2 = g[e1].abs().to_numpy(), g[e2].abs().to_numpy()
        d = a2 - a1
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        m1, m2 = a1.mean(), a2.mean()
        row.update({"n": len(g), "mae_1": m1, "mae_2": m2, "diff_mae": m2 - m1,
                    "rel_diff": (m2 - m1) / m1 if m1 > 0 else np.nan,
                    "share_2_better": float((a2 < a1 - 1e-12).mean()), "share_2_worse": float((a2 > a1 + 1e-12).mean()),
                    "bias_1": g[e1].mean(), "bias_2": g[e2].mean()})
        if ci:
            row["ci_low"], row["ci_high"] = cluster_ci(d, g[cluster].to_numpy())
        rows.append(row)
    return pd.DataFrame(rows)


def histogram(err: np.ndarray, edges: np.ndarray) -> np.ndarray:
    e = np.clip(np.asarray(err, dtype="float64"), edges[0], edges[-1] - 1e-9)
    return np.histogram(e[np.isfinite(e)], bins=edges)[0]


def sign_word(x: float, better: str = "meilleure", worse: str = "moins bonne", tol: float = 1e-9) -> str:
    return better if x < -tol else (worse if x > tol else "équivalente")


def ci_text(lo: float, hi: float, digits: int = 3) -> str:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "IC non calculable"
    inc = "inclut 0" if lo <= 0 <= hi else "exclut 0"
    return f"IC 95 % [{lo:+.{digits}f} ; {hi:+.{digits}f}], {inc}"
