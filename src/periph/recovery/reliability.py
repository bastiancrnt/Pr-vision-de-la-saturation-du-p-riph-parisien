"""Indicateurs de fiabilité des semaines reconstruites (section 11).

Seules des grandeurs CONNUES en production servent de prédicteurs (couverture, interruptions, voisinage,
distances KNN...) ; l'erreur réelle ne sert qu'à l'apprentissage (cas de développement) et au contrôle
(cas hors échantillon). Deux prédicteurs :
- table de classes (lisible) : quantile de l'erreur absolue observé en développement dans la classe de la
  semaine (repli hiérarchique si l'effectif est insuffisant) ;
- régression ridge de log(|erreur| + 0,02) sur les indicateurs standardisés (diagnostic de rang).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEG_INDICATORS = ["coverage", "n_missing_h", "n_gaps", "max_gap_h", "n_full_missing_days", "spatial_availability",
                  "ring_simultaneous_share", "knn_best_distance", "knn_dispersion"]
RING_INDICATORS = ["cell_coverage", "temporal_coverage", "max_simultaneous_missing_share", "hours_missing_ge20pct",
                   "hours_missing_ge50pct", "hours_missing_ge90pct"]


def segment_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Classes du tronçon-semaine, de la plus fine (niveau 0) à la plus grossière."""
    gap = pd.cut(df["max_gap_h"], [-1, 6, 24, 72, 10_000], labels=["<=6h", "7-24h", "25-72h", ">72h"]).astype(str)
    full = df["n_full_missing_days"].clip(upper=3).astype(int).astype(str)
    spatial = np.where(df["spatial_availability"].fillna(0) >= 0.5, "voisins>=50%", "voisins<50%")
    cov = pd.cut(df["coverage"], [-0.01, 0.5, 0.75, 0.9, 1.01], labels=["<50%", "50-75%", "75-90%", ">=90%"]).astype(str)
    return pd.DataFrame({"L0": gap + "|" + full + "|" + spatial + "|" + cov, "L1": gap + "|" + full + "|" + spatial,
                         "L2": gap + "|" + full, "L3": full}, index=df.index)


def ring_bins(df: pd.DataFrame) -> pd.DataFrame:
    cov = pd.cut(df["cell_coverage"], [-0.01, 0.6, 0.8, 0.9, 0.95, 1.01],
                 labels=["<60%", "60-80%", "80-90%", "90-95%", ">=95%"]).astype(str)
    sim = pd.cut(df["hours_missing_ge50pct"], [-1, 0, 12, 48, 10_000], labels=["0h", "1-12h", "13-48h", ">48h"]).astype(str)
    gen = np.where(df["hours_missing_ge90pct"] > 0, "panne_generale", "pas_de_panne_generale")
    return pd.DataFrame({"L0": cov + "|" + sim + "|" + gen, "L1": cov + "|" + sim, "L2": cov, "L3": "all"},
                        index=df.index)


@dataclass
class BinnedErrorModel:
    """Quantile de l'erreur absolue par classe, appris sur les cas de développement."""

    level: str                    # segment | ring
    quantile: float
    min_cases: int
    tables: list[pd.Series] | None = None
    global_value: float = np.nan

    def _bins(self, df: pd.DataFrame) -> pd.DataFrame:
        return segment_bins(df) if self.level == "segment" else ring_bins(df)

    def fit(self, df: pd.DataFrame) -> BinnedErrorModel:
        b = self._bins(df)
        ae = df["error"].abs()
        self.tables = []
        for lvl in ("L0", "L1", "L2", "L3"):
            g = ae.groupby(b[lvl])
            q = g.quantile(self.quantile)
            self.tables.append(q[g.size() >= self.min_cases])
        self.global_value = float(ae.quantile(self.quantile)) if len(ae) else np.nan
        return self

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(erreur prévue, niveau de classe utilisé ; 4 = valeur globale)."""
        b = self._bins(df)
        pred = np.full(len(df), np.nan)
        used = np.full(len(df), 4)
        for i, (lvl, table) in enumerate(zip(("L0", "L1", "L2", "L3"), self.tables or [])):
            v = b[lvl].map(table).to_numpy(dtype="float64")
            take = np.isnan(pred) & np.isfinite(v)
            pred[take] = v[take]
            used[take] = i
        pred[np.isnan(pred)] = self.global_value
        return pred, used

    def table(self) -> pd.DataFrame:
        return pd.concat([t.rename("predicted_abs_error").rename_axis("bin").reset_index().assign(bin_level=f"L{i}")
                          for i, t in enumerate(self.tables or [])], ignore_index=True)


def spearman(x: pd.Series, y: pd.Series) -> float:
    ok = x.notna() & y.notna()
    if ok.sum() < 5:
        return np.nan
    rx, ry = x[ok].rank(), y[ok].rank()
    if rx.nunique() < 2 or ry.nunique() < 2:       # indicateur constant dans le groupe : corrélation non définie
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def indicator_correlations(df: pd.DataFrame, indicators: list[str]) -> pd.DataFrame:
    rows = []
    for (period, fw), g in df.groupby(["period", "framework"]):
        ae = g["error"].abs()
        for c in indicators:
            if c in g:
                rows.append({"period": period, "framework": fw, "indicator": c, "spearman_vs_abs_error": spearman(g[c], ae),
                             "n": int(g[c].notna().sum())})
    return pd.DataFrame(rows)


def ridge_log_error(dev: pd.DataFrame, other: pd.DataFrame, indicators: list[str], alpha: float = 1.0
                    ) -> tuple[np.ndarray, pd.DataFrame]:
    """Ridge sur log(|e| + 0,02) : ajusté sur `dev`, prédit `other`. Renvoie prédictions et coefficients."""
    cols = [c for c in indicators if c in dev and dev[c].notna().any()]
    if len(dev) < 10 or not cols:
        return np.full(len(other), np.nan), pd.DataFrame(columns=["term", "coefficient"])

    def design(f: pd.DataFrame, med: pd.Series, mu: pd.Series, sd: pd.Series) -> np.ndarray:
        x = f[cols].astype(float)
        miss = x.isna().astype(float).add_suffix("_missing")
        z = ((x.fillna(med) - mu) / sd).fillna(0.0)
        return np.column_stack([np.ones(len(f)), z.to_numpy(), miss.to_numpy()])

    med = dev[cols].median()
    filled = dev[cols].fillna(med)
    mu, sd = filled.mean(), filled.std().replace(0, 1)
    X = design(dev, med, mu, sd)
    y = np.log(dev["error"].abs().to_numpy() + 0.02)
    pen = alpha * np.eye(X.shape[1])
    pen[0, 0] = 1e-8
    beta = np.linalg.lstsq(X.T @ X + pen, X.T @ y, rcond=None)[0]
    coef = pd.DataFrame({"term": ["intercept", *cols, *[f"{c}_missing" for c in cols]], "coefficient": beta})
    return np.exp(design(other, med, mu, sd) @ beta) - 0.02, coef


def calibration(df: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    """Par décile de l'erreur prévue : erreur prévue moyenne, MAE réalisée, part sous la prévision."""
    f = df.assign(pred=pred, ae=df["error"].abs())
    rows = []
    for (period, fw), g in f.groupby(["period", "framework"]):
        if len(g) < 10:
            continue
        dec = pd.qcut(g["pred"].rank(method="first"), 10, labels=False)
        for d, h in g.groupby(dec):
            rows.append({"period": period, "framework": fw, "decile": int(d), "n": len(h),
                         "mean_predicted": h["pred"].mean(), "mae": h["ae"].mean(),
                         "p90_ae": h["ae"].quantile(0.9), "share_below_prediction": float((h["ae"] <= h["pred"]).mean())})
    return pd.DataFrame(rows)


def tradeoff_curves(df: pd.DataFrame, pred: np.ndarray, tolerances: tuple[float, ...]) -> pd.DataFrame:
    """Courbes précision / récupération : on accepte les semaines par erreur prévue croissante."""
    rows = []
    f = df.assign(pred=pred, ae=df["error"].abs())
    for (period, fw), g in f.groupby(["period", "framework"]):
        g = g.sort_values("pred")
        n = len(g)
        ae = g["ae"].to_numpy()
        pr = g["pred"].to_numpy()
        for share in np.linspace(0.05, 1.0, 20):
            k = max(1, int(round(share * n)))
            acc = ae[:k]
            rec = {"period": period, "framework": fw, "accepted_share": k / n, "score_threshold": pr[k - 1],
                   "mae_accepted": acc.mean(), "p90_accepted": np.quantile(acc, 0.9)}
            for t in tolerances:
                rec[f"share_within_{t}"] = float((acc <= t).mean())
            rows.append(rec)
        for t in tolerances:                       # règle « erreur prévue <= tolérance »
            acc_mask = pr <= t
            rows.append({"period": period, "framework": fw, "rule_tolerance": t,
                         "accepted_share": acc_mask.mean(),
                         "mae_accepted": ae[acc_mask].mean() if acc_mask.any() else np.nan,
                         f"share_within_{t}": float((ae[acc_mask] <= t).mean()) if acc_mask.any() else np.nan})
    return pd.DataFrame(rows)


def reliability_analysis(weekly: pd.DataFrame, method: str, level: str, quantile: float, min_cases: int,
                         tolerances: tuple[float, ...]) -> tuple[BinnedErrorModel, dict[str, pd.DataFrame]]:
    """Ajuste les prédicteurs d'erreur sur le développement (cadre historique) et les contrôle hors échantillon."""
    w = weekly[(weekly["method"] == method) & (weekly["level"] == level) & weekly["estimate"].notna()].copy()
    ind = SEG_INDICATORS if level == "segment" else RING_INDICATORS
    dev = w[(w["period"] == "dev") & (w["framework"] == "historical")]
    model = BinnedErrorModel(level, quantile, min_cases).fit(dev)
    pred, used = model.predict(w)
    w["predicted_abs_error"] = pred
    w["bin_level_used"] = used
    ridge_pred, coef = ridge_log_error(dev, w, ind)
    w["ridge_predicted_abs_error"] = ridge_pred
    tables = {
        "indicator_spearman": indicator_correlations(w, ind + ["predicted_abs_error", "ridge_predicted_abs_error"]),
        "binned_model": model.table(),
        "ridge_coefficients": coef,
        "calibration_binned": calibration(w, pred),
        "tradeoff_curves": tradeoff_curves(w, pred, tolerances),
        "by_scenario": w.groupby(["period", "framework", "scenario"]).apply(
            lambda g: pd.Series({"n": len(g), "mae": g["error"].abs().mean(),
                                 "share_below_predicted": float((g["error"].abs() <= g["predicted_abs_error"]).mean()),
                                 "spearman_pred": spearman(g["predicted_abs_error"], g["error"].abs())})).reset_index(),
    }
    tables = {f"{level}_{k}": v.assign(method=method) for k, v in tables.items()}
    return model, tables
