"""Politique d'utilisation des semaines par composante (D23-D26) : une table par approche spatiale.

Une ligne par (unité, semaine) avec :
- `train_ok`, `y`, `weight` : apprentissage du niveau hebdomadaire (stratégie A, réentraînements de C) ;
- `corr_ok` : semaine utilisable par les corrections B et l'anomalie C ;
- `status`, `reason` : motif d'utilisation ou d'exclusion ; `estimated_error` : erreur hebdomadaire estimée.

Politiques :
- `legacy` (D19, référence) : `is_usable` (couverture temporelle >= 0,90, filtre spatial horaire 0,80 pour les
  cercles), cible observée ou `k_offline` ; corrections sur les semaines de couverture >= `min_pair_coverage` ;
- `adaptive` : semaine admissible (D23) et reconstruite (D24), garde-fous, filtre d'erreur et pondération (D25).

Erreur estimée (proxy D25, points de k) : z_q x sqrt(sum_m n_m s_m^2 + sum_j (s_j h_j)^2) / heures ouvertes, où n_m
est le nombre de cellules horaires reconstruites par la méthode m (erreur s_m), h_j les heures de chaque journée
reconstruite directement (erreur s_j), z_q le quantile (1 + q) / 2 d'une loi normale. Cercle : moyenne des erreurs
des tronçons utilisés (borne prudente). Une semaine entièrement observée a une erreur nulle.
Le module ne lit aucune observation : il ne fait qu'appliquer des règles aux tables agrégées.
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from periph.config import WeeklyForecastConfig

KEYS = ["unit_id", "week_start"]
POLICY_COLUMNS = ["approach", "unit_id", "direction", "iso_year", "iso_week", "week_start", "week_end", "train_ok",
                  "y", "weight", "corr_ok", "status", "reason", "estimated_error", "admissible", "reconstructed",
                  "reconstructed_cell_share", "n_daily_direct_days"]


def segment_error(seg: pd.DataFrame, w: WeeklyForecastConfig) -> np.ndarray:
    """Erreur hebdomadaire estimée de chaque tronçon-semaine (NaN si non admissible)."""
    rel = w.reliability
    var = np.zeros(len(seg))
    for m, s in rel.cell_rmse.items():
        var += seg[f"n_cells_{m}"].to_numpy("float64") * float(s) ** 2
    var += seg["n_cells_failed"].to_numpy("float64") * float(max(rel.cell_rmse.values())) ** 2
    for m, s in rel.day_rmse.items():
        var += seg[f"sumsq_hours_{m}"].to_numpy("float64") * float(s) ** 2
    z = NormalDist().inv_cdf((1 + rel.quantile) / 2)
    open_h = (seg["n_hours_expected"] - seg["n_closed_hours"]).to_numpy("float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        err = z * np.sqrt(var) / open_h
    return np.where(seg["admissible"].to_numpy(bool), err, np.nan)


def ring_error(ring: pd.DataFrame, seg: pd.DataFrame, seg_err: np.ndarray) -> np.ndarray:
    """Erreur estimée d'un cercle : moyenne des erreurs des tronçons-semaines admissibles du cercle."""
    s = seg.assign(_e=seg_err)
    s = s[s["admissible"]]
    mean = s.groupby(["direction", "week_start"])["_e"].mean()
    out = pd.MultiIndex.from_frame(ring[["direction", "week_start"]]).map(mean.to_dict()).to_numpy("float64") \
        if len(mean) else np.full(len(ring), np.nan)
    return np.where(ring["admissible"].to_numpy(bool), out, np.nan)


def weights_from_error(err: np.ndarray, w: WeeklyForecastConfig) -> np.ndarray:
    wt = w.reliability.weighting
    if not wt.enabled:
        return np.ones(len(err))
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = wt.reference_tolerance / np.maximum(err, 1e-9)
    return np.where(np.isfinite(err), np.clip(raw, wt.min_weight, 1.0), 1.0)


def legacy_table(weekly: pd.DataFrame, w: WeeklyForecastConfig) -> pd.DataFrame:
    """Politique D19 : règles et cibles inchangées (référence)."""
    col = "k_mean_observed" if w.target_series == "observed" else "k_mean_with_reconstructed"
    t = weekly.copy()
    t["y"] = t[col]
    t["train_ok"] = t["is_usable"].astype(bool) & np.isfinite(t["y"])
    t["weight"] = 1.0
    t["corr_ok"] = t["temporal_coverage"] >= w.coverage.min_pair_coverage
    t["status"] = np.where(t["train_ok"], "used", "excluded")
    t["reason"] = np.where(t["train_ok"], "legacy_usable", "legacy_coverage_below_threshold")
    t["estimated_error"] = np.nan
    t["admissible"] = t["is_usable"].astype(bool)
    t["reconstructed"] = t["n_cells_reconstructed"] > 0
    share = (t["n_cells_reconstructed"] / t["n_cells_expected"]).to_numpy("float64")
    t["reconstructed_cell_share"] = np.where(t["train_ok"] & (w.target_series != "observed"), share, 0.0)
    t["n_daily_direct_days"] = 0
    return t[POLICY_COLUMNS]


def adaptive_table(recon: pd.DataFrame, seg_err_or_ring: np.ndarray, w: WeeklyForecastConfig) -> pd.DataFrame:
    """Politique adaptative à partir d'une table de reconstruction (tronçons ou cercles)."""
    g = w.reliability.guards
    t = recon.copy()
    t["estimated_error"] = seg_err_or_ring
    col = "k_mean_adaptive" if w.target_series == "adaptive" else "k_mean_weekly_direct"
    t["y"] = t[col]
    adm = t["admissible"].to_numpy(bool)
    n_rec_cells = (t["n_cells_interpolation"] + t["n_cells_spatial"] + t["n_cells_calendar_profile"]
                   + t["n_hours_daily_direct"]).to_numpy("float64")
    n_seg = t["n_segments"] if "n_segments" in t else 1
    open_h = (t["n_hours_expected"] * n_seg - t["n_closed_hours"]).to_numpy("float64")
    full_guard = np.zeros(len(t), bool) if g.max_full_missing_days is None \
        else (t["n_full_missing_days"] > g.max_full_missing_days).to_numpy()
    closure = (t["n_closed_hours"] > 0).to_numpy() & g.exclude_weeks_with_closures
    tol_fail = (t["estimated_error"] > w.reliability.error_filter.tolerance).to_numpy() \
        & w.reliability.error_filter.enabled
    conditions = [~adm, full_guard, (t["raw_coverage"] < g.min_raw_coverage).to_numpy(), closure,
                  (t["residual_coverage"] < g.min_residual_coverage).to_numpy(), ~np.isfinite(t["y"].to_numpy("float64")),
                  tol_fail]
    reasons = ["", "guard_full_missing_days", "guard_raw_coverage", "closure_week", "guard_residual_coverage",
               "reconstruction_failed", "error_above_tolerance"]
    reason = np.select(conditions, reasons, default="")
    reason = np.where(~adm, t["admissibility_reason"].astype(str).to_numpy(), reason)
    guarded = adm & np.isin(reason, reasons[1:5])
    t["train_ok"] = reason == ""
    t["reconstructed"] = n_rec_cells > 0
    t["status"] = np.where(t["train_ok"], np.where(t["reconstructed"], "used_reconstructed", "used_observed_complete"),
                           np.where(adm, "excluded_after_reconstruction", "excluded_not_admissible"))
    t["reason"] = np.where(t["train_ok"], t["status"], reason)
    t["weight"] = np.where(t["train_ok"], weights_from_error(t["estimated_error"].to_numpy("float64"), w), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        t["reconstructed_cell_share"] = np.where(t["train_ok"], n_rec_cells / open_h, 0.0)
    t["n_daily_direct_days"] = t["n_days_knn"] + t["n_days_calendar_coefficient"]
    # Corrections B / C : semaine admissible et hors garde-fous (comparaison sur cellules observées ou niveau
    # reconstruit selon `usage.corrections`) ; le filtre d'erreur ne concerne que les valeurs reconstruites.
    t["corr_ok"] = adm & ~guarded if w.usage.corrections == "observed_matched" else t["train_ok"]
    return t[POLICY_COLUMNS]


def build_policy_tables(w: WeeklyForecastConfig, weekly: dict[str, pd.DataFrame],
                        recon: dict[str, pd.DataFrame] | None) -> dict[str, pd.DataFrame]:
    """Tables de politique par approche (`weekly` : agrégations D19 ; `recon` : tables `segment_weeks`,
    `ring_weeks` de la reconstruction adaptative)."""
    out = {}
    if w.coverage_policy == "legacy":
        for a, g in weekly.items():
            out[a] = legacy_table(g, w)
        return out
    if recon is None:
        raise ValueError("Politique adaptative : tables de reconstruction absentes (étape weekly_reconstruction)")
    seg = recon["segment_weeks"]
    seg_err = segment_error(seg, w)
    out["segment"] = adaptive_table(seg, seg_err, w)
    if "ring_weeks" in recon:
        ring = recon["ring_weeks"]
        out["ring"] = adaptive_table(ring, ring_error(ring, seg, seg_err), w)
    return {a: t for a, t in out.items() if a in weekly or a in w.spatial_approaches}


def status_by_year(policy: dict[str, pd.DataFrame], legacy: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Effectifs par approche, année ISO et motif ; semaines admissibles avant / exploitables après reconstruction."""
    frames = []
    for a, t in policy.items():
        g = t.groupby("iso_year")
        f = pd.DataFrame({
            "n_unit_weeks": g.size(), "admissible_before_reconstruction": g["admissible"].sum(),
            "used_for_training": g["train_ok"].sum(), "used_reconstructed": g.apply(
                lambda x: int((x["train_ok"] & x["reconstructed"]).sum()), include_groups=False),
            "usable_for_corrections": g["corr_ok"].sum(), "sum_weights": g["weight"].sum(),
            "mean_reconstructed_cell_share_used": g.apply(
                lambda x: float(x.loc[x["train_ok"], "reconstructed_cell_share"].mean()) if x["train_ok"].any()
                else np.nan, include_groups=False)}).reset_index()
        f["excluded"] = f["n_unit_weeks"] - f["used_for_training"]
        if legacy is not None and a in legacy:
            lg = legacy[a].groupby("iso_year")["train_ok"].sum().rename("legacy_usable")
            f = f.merge(lg.reset_index(), on="iso_year", how="left")
        frames.append(f.assign(approach=a))
    out = pd.concat(frames, ignore_index=True)
    return out[["approach"] + [c for c in out.columns if c != "approach"]]


def reasons_by_year(policy: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = [t.groupby(["iso_year", "reason"]).size().rename("n").reset_index().assign(approach=a)
              for a, t in policy.items()]
    return pd.concat(frames, ignore_index=True)[["approach", "iso_year", "reason", "n"]]


def weight_distribution(policy: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for a, t in policy.items():
        wv = t.loc[t["train_ok"], "weight"]
        rec = t.loc[t["train_ok"] & t["reconstructed"], "weight"]
        q = wv.quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]) if len(wv) else pd.Series(dtype=float)
        rows.append({"approach": a, "n_used": len(wv), "n_reconstructed": len(rec), "sum_weights": float(wv.sum()),
                     "share_weight_lt_1": float((wv < 1).mean()) if len(wv) else np.nan,
                     **{f"q{int(k * 100):02d}": float(v) for k, v in q.items()}})
    return pd.DataFrame(rows)
