"""Niveaux annuels, normalisations, profils saisonniers et lissages descriptifs (une unité = cercle ou tronçon).

Définitions (unité u, année ISO Y, semaine ISO w, y = niveau hebdomadaire de k) :
- niveau brut L_raw(u, Y) = moyenne de y sur les semaines valides de l'année (biaisé si des semaines manquent :
  une année privée de l'été paraît plus chargée) ; médiane L_med ;
- profil saisonnier multiplicatif S(u, w) : moyenne sur les années de référence de y / L(u, Y), normalisée à une
  moyenne 1 sur les semaines 1 à 52 ; itéré avec le niveau désaisonnalisé ;
- niveau désaisonnalisé L_sa(u, Y) = moyenne de y / S(u, w) sur les semaines valides : estimation du niveau
  structurel indépendante des semaines présentes (si le profil est stable) ;
- normalisation multiplicative z = y / L ; additive z = y - L ;
- semaine 53 : profil de la semaine 53 si au moins deux années l'observent, sinon profil de la semaine 52.
Les valeurs manquantes restent manquantes (jamais 0).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.weekly_stats import tools as T

KEY = ["unit_id", "iso_year"]
DERIVED = ["S", "L", "z", "z_add", "deseason", "_r", "_z", "ref_S", "L_loyo"]


def base(df: pd.DataFrame) -> pd.DataFrame:
    """Retire les colonnes dérivées d'un calcul précédent (évite les collisions lors des fusions)."""
    return df.drop(columns=[c for c in DERIVED if c in df.columns])


def _profile_from_ratios(df: pd.DataFrame, col: str, min_years_w53: int = 2) -> pd.DataFrame:
    """Profil (unit_id, iso_week) = moyenne des rapports par semaine ISO, normalisé (moyenne 1 sur 1-52)."""
    g = df.groupby(["unit_id", "iso_week"])[col].agg(["mean", "count"]).reset_index()
    p = g.pivot(index="unit_id", columns="iso_week", values="mean").reindex(columns=range(1, 54))
    cnt = g.pivot(index="unit_id", columns="iso_week", values="count").reindex(columns=range(1, 54)).fillna(0)
    p[53] = np.where(cnt[53] >= min_years_w53, p[53], p[52])
    base = p[list(range(1, 53))].mean(axis=1)
    p = p.div(base, axis=0)
    p.columns = pd.Index(range(1, 54), name="iso_week")
    p.index.name = "unit_id"
    out = p.stack(future_stack=True).rename("S").reset_index()
    return out


def seasonal_profile(df: pd.DataFrame, years: list[int], iterations: int = 2,
                     exclude_year: int | None = None) -> pd.DataFrame:
    """Profil multiplicatif par unité, estimé sur `years` (moins `exclude_year`) ; colonnes unit_id, iso_week, S."""
    d = base(df[df["iso_year"].isin(years) & np.isfinite(df["y"])])
    if exclude_year is not None:
        d = d[d["iso_year"] != exclude_year]
    if d.empty:
        return pd.DataFrame(columns=["unit_id", "iso_week", "S"])
    lev = d.groupby(KEY)["y"].transform("mean")
    d = d.assign(_r=d["y"] / lev)
    prof = _profile_from_ratios(d, "_r")
    for _ in range(max(int(iterations) - 1, 0)):
        m = d.merge(prof, on=["unit_id", "iso_week"], how="left")
        lev = (m["y"] / m["S"]).groupby([m["unit_id"], m["iso_year"]]).transform("mean")
        m["_r"] = m["y"] / lev
        prof = _profile_from_ratios(m, "_r")
    return prof


def additive_profile(df: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    d = df[df["iso_year"].isin(years) & np.isfinite(df["y"])]
    d = d.assign(_a=d["y"] - d.groupby(KEY)["y"].transform("mean"))
    g = d.groupby(["unit_id", "iso_week"])["_a"].mean().rename("A").reset_index()
    return g


def annual_levels(df: pd.DataFrame, profile: pd.DataFrame | None, min_weeks: int) -> pd.DataFrame:
    """Niveaux annuels par unité : brut, médian, désaisonnalisé (si profil), effectifs et fiabilité."""
    d = base(df[np.isfinite(df["y"])])
    g = d.groupby(["unit_id", "direction", "iso_year"])
    out = g["y"].agg(n_weeks="count", level_raw_mean="mean", level_median="median", std="std").reset_index()
    if profile is not None and len(profile):
        m = d.merge(profile, on=["unit_id", "iso_week"], how="left")
        m["_d"] = m["y"] / m["S"]
        sa = m.groupby(["unit_id", "iso_year"])["_d"].mean().rename("level_season_adjusted").reset_index()
        out = out.merge(sa, on=["unit_id", "iso_year"], how="left")
    else:
        out["level_season_adjusted"] = np.nan
    out["reliable"] = out["n_weeks"] >= int(min_weeks)
    return out


def level_column(how: str) -> str:
    return {"raw_mean": "level_raw_mean", "median": "level_median",
            "season_adjusted": "level_season_adjusted"}[how]


def normalize(df: pd.DataFrame, levels: pd.DataFrame, level_col: str, method: str, out: str = "z") -> pd.DataFrame:
    """Ajoute la colonne normalisée `out` (y / L ou y - L) et le niveau utilisé `L`."""
    m = base(df).merge(levels[["unit_id", "iso_year", level_col]].rename(columns={level_col: "L"}),
                 on=["unit_id", "iso_year"], how="left")
    m[out] = m["y"] / m["L"] if method == "multiplicative" else m["y"] - m["L"]
    return m


def normalized_frame(df: pd.DataFrame, cfg, method: str | None = None, profile_years: list[int] | None = None
                     ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(données normalisées, niveaux annuels, profil) selon la configuration (niveau principal, profil)."""
    py = profile_years or cfg.profile_years()
    prof = seasonal_profile(df, py, cfg.normalization.profile_iterations)
    lev = annual_levels(df, prof, cfg.data.min_weeks_per_year)
    col = level_column(cfg.normalization.level)
    if lev[col].isna().all():
        col = "level_raw_mean"
    z = normalize(df, lev, col, method or cfg.normalization.main)
    return z, lev, prof


def loyo_reference(df: pd.DataFrame, years: list[int], harmonics: int) -> pd.DataFrame:
    """Référence saisonnière lisse laissant l'année cible de côté (Fourier sur y / L_sa des autres années).

    Renvoie, pour chaque ligne valide de `df`, `ref_S` (profil lisse estimé sans l'année de la ligne) et `L_loyo`
    (niveau désaisonnalisé de l'année de la ligne avec ce profil) : l'écart y / (L_loyo x ref_S) - 1 mesure ce que
    la saisonnalité lisse des autres années n'explique pas.
    """
    frames = []
    d = base(df[np.isfinite(df["y"])])
    for y0 in sorted(d["iso_year"].unique()):
        others = [y for y in years if y != y0]
        if not others:
            continue
        prof = seasonal_profile(d, others, 2)
        hist = d[d["iso_year"].isin(others)].merge(prof, on=["unit_id", "iso_week"], how="left")
        lev_h = (hist["y"] / hist["S"]).groupby([hist["unit_id"], hist["iso_year"]]).transform("mean")
        hist = hist.assign(_z=hist["y"] / lev_h)
        tgt = d[d["iso_year"] == y0]
        cols = []
        for u, g in hist.groupby("unit_id"):
            t = tgt[tgt["unit_id"] == u]
            if t.empty or g["_z"].notna().sum() < 2 * harmonics + 5:
                continue
            beta = T.lstsq_fit(T.fourier_basis(g["year_fraction"], harmonics), g["_z"].to_numpy("float64"))
            s = T.fourier_basis(t["year_fraction"], harmonics) @ beta
            cols.append(pd.DataFrame({"unit_id": u, "week_start": t["week_start"].to_numpy(), "ref_S": s}))
        if not cols:
            continue
        r = pd.concat(cols, ignore_index=True)
        tt = tgt.merge(r, on=["unit_id", "week_start"], how="inner")
        tt["L_loyo"] = (tt["y"] / tt["ref_S"]).groupby(tt["unit_id"]).transform("mean")
        frames.append(tt[["unit_id", "week_start", "ref_S", "L_loyo"]])
    if not frames:
        return pd.DataFrame(columns=["unit_id", "week_start", "ref_S", "L_loyo"])
    return pd.concat(frames, ignore_index=True)


# =========================================================================== lissages descriptifs
def smoother_names(cfg) -> list[str]:
    s = cfg.seasonality
    return (["raw"] + [f"ma_{w}" for w in s.moving_average_windows] + [f"kern_{h:g}" for h in s.kernel_bandwidths]
            + [f"fourier_{k}" for k in s.fourier_harmonics] + [f"spline_{k}" for k in s.spline_knots])


def week_profile(hist: pd.DataFrame, col: str = "z") -> np.ndarray:
    """Profil brut sur 52 positions (semaine 53 rattachée à la 52)."""
    w = hist["iso_week"].clip(upper=52).to_numpy() - 1
    v = hist[col].to_numpy("float64")
    ok = np.isfinite(v)
    s = np.bincount(w[ok], v[ok], minlength=52)
    n = np.bincount(w[ok], minlength=52)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / n, np.nan)


def fit_smoother(name: str, hist: pd.DataFrame, ridge: float = 1e-6, col: str = "z"):
    """Ajuste un lissage sur des données normalisées (iso_week, year_fraction, z) ; renvoie f(targets) -> valeurs."""
    kind, _, par = name.partition("_")
    if kind in ("raw", "ma", "kern"):
        prof = week_profile(hist, col)
        if kind == "ma":
            prof = T.cyclic_moving_average(prof, int(par))
        elif kind == "kern":
            prof = T.cyclic_kernel(prof, float(par))

        def f(t: pd.DataFrame) -> np.ndarray:
            return prof[t["iso_week"].clip(upper=52).to_numpy() - 1]
        return f
    if kind in ("fourier", "spline"):
        k = int(par)
        basis = (lambda x: T.fourier_basis(x, k)) if kind == "fourier" else (lambda x: T.cyclic_spline_basis(x, k))
        y = hist[col].to_numpy("float64")
        if np.isfinite(y).sum() < basis(np.zeros(1)).shape[1] + 2:
            return lambda t: np.full(len(t), np.nan)
        beta = T.lstsq_fit(basis(hist["year_fraction"].to_numpy("float64")), y, ridge if kind == "spline" else 0.0)
        return lambda t: basis(t["year_fraction"].to_numpy("float64")) @ beta
    raise ValueError(f"lissage inconnu : {name}")
