#!/usr/bin/env python
"""Analyse statistique descriptive du taux d'occupation (k) du périphérique parisien.

Programme autonome (pandas, numpy, pyarrow, matplotlib). Produit graphiques PNG,
tableaux CSV et un rapport texte sans interprétation dans reports/analyse_statistique/.

Usage :
    python analyse_statistique.py [--years 2022 2023 2024 2025] [--min-cov-spatial 0.8] ...

Seuils par défaut : src/periph/config.py (provisoires, surchargeables en ligne de commande).
"""
from __future__ import annotations

import argparse
import sys
import time
import unicodedata
from contextlib import contextmanager
from datetime import date as _date
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from periph import config as CFG  # noqa: E402

# --------------------------------------------------------------------------- constantes
SUBDIRS = {
    "00": "00_qualite",
    "01": "01_profils_horaires",
    "02": "02_profils_journaliers",
    "03": "03_profils_hebdomadaires",
    "04": "04_profils_mensuels",
    "05": "05_calendrier",
    "06": "06_analyse_spatiale",
    "07": "07_stabilite",
}
QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
DOW_NAMES = {0: "1-lun", 1: "2-mar", 2: "3-mer", 3: "4-jeu", 4: "5-ven", 5: "6-sam", 6: "7-dim"}
DOW_SHORT = ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"]
NO_VAC = "normale"
VAC_COL = "type_sem_vacances"
VAC_ORDER = ["normale", "pre_vacances", "vacances_debut", "vacances", "vacances_fin", "rentree"]
UNKNOWN = "inconnu"
DPI = 150
BAND_50_MAX_SERIES = 7   # bande P25-P75 tracée si nb de courbes <= 7
BAND_80_MAX_SERIES = 3   # bande P10-P90 tracée si nb de courbes <= 3

OUT = Path("reports/analyse_statistique")
SAVED: list[Path] = []
REPORT: list[str] = []


# --------------------------------------------------------------------------- utilitaires
@contextmanager
def step(name: str):
    """Affiche la progression et la durée d'une étape."""
    t0 = time.perf_counter()
    print(f"[{time.strftime('%H:%M:%S')}] >> {name}", flush=True)
    yield
    print(f"[{time.strftime('%H:%M:%S')}]    {name} terminé en {time.perf_counter() - t0:.1f} s", flush=True)


def _norm_txt(s: str) -> str:
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()


def save_csv(df: pd.DataFrame, sub: str, name: str, index: bool = False) -> Path:
    path = OUT / SUBDIRS[sub] / f"{name}.csv"
    df.to_csv(path, index=index, encoding="utf-8")
    SAVED.append(path)
    return path


def save_fig(fig, sub: str, name: str) -> Path:
    path = OUT / SUBDIRS[sub] / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    SAVED.append(path)
    return path


def rep(title: str, obj=None, max_rows: int = 80) -> None:
    """Ajoute une section au rapport global."""
    REPORT.append("")
    REPORT.append("=" * 100)
    REPORT.append(title)
    REPORT.append("=" * 100)
    if obj is None:
        return
    if isinstance(obj, pd.DataFrame):
        with pd.option_context("display.width", 250, "display.max_columns", 40,
                               "display.float_format", lambda x: f"{x:.4f}"):
            REPORT.append(obj.head(max_rows).to_string(index=False))
            if len(obj) > max_rows:
                REPORT.append(f"... ({len(obj)} lignes au total, voir CSV)")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            REPORT.append(f"{k} : {v}")
    else:
        REPORT.append(str(obj))


def expected_hours(dates: pd.Series) -> np.ndarray:
    """Heures locales attendues par jour : 23 le dernier dimanche de mars, 24 sinon."""
    d = pd.to_datetime(pd.Series(dates))
    spring = (d.dt.month == 3) & (d.dt.day_of_week == 6) & (d.dt.day >= 25)
    return np.where(spring.values, 23, 24)


# --------------------------------------------------------------------------- statistiques
STAT_COLS = ["n_mesures_brutes", "n_obs", "couverture_moy", "moyenne", "mediane", "variance",
             "ecart_type", "cv", "minimum", "p05", "p10", "p25", "p50", "p75", "p90", "p95",
             "maximum", "iqr"]


def describe(df: pd.DataFrame, by: Iterable[str], value: str,
             raw_col: str = "n_meas", cov_col: str = "coverage") -> pd.DataFrame:
    """Statistiques de dispersion de `value` par groupe (valeurs manquantes exclues)."""
    by = list(by)
    sub = df[df[value].notna()]
    if not by:
        sub = sub.assign(_ensemble="ensemble")
        by = ["_ensemble"]
    if sub.empty:
        return pd.DataFrame(columns=by + STAT_COLS)
    g = sub.groupby(by, observed=True, sort=True)
    v = g[value]
    res = pd.DataFrame({
        "n_obs": v.size(), "moyenne": v.mean(), "mediane": v.median(), "variance": v.var(),
        "ecart_type": v.std(), "minimum": v.min(), "maximum": v.max(),
    })
    q = v.quantile(QUANTILES).unstack(level=-1)
    q.columns = [f"p{int(round(c * 100)):02d}" for c in q.columns]
    res = res.join(q)
    res["cv"] = res["ecart_type"] / res["moyenne"]
    res["iqr"] = res["p75"] - res["p25"]
    res["n_mesures_brutes"] = g[raw_col].sum() if raw_col in sub.columns else np.nan
    res["couverture_moy"] = g[cov_col].mean() if cov_col in sub.columns else np.nan
    return res[STAT_COLS].reset_index()


def diffs_vs_ref(stats: pd.DataFrame, keys: list[str], cat: str, ref,
                 metrics: tuple[str, ...] = ("moyenne", "mediane")) -> pd.DataFrame:
    """Différences absolues et relatives de chaque catégorie par rapport à `ref`, à clés identiques."""
    s = stats.copy()
    keys = list(keys)
    if not keys:
        s["_tout"] = "tout"
        keys = ["_tout"]
    ref_df = s[s[cat] == ref].set_index(keys)[list(metrics) + ["n_obs"]]
    oth = s[s[cat] != ref].set_index(keys)[[cat] + list(metrics) + ["n_obs"]]
    if ref_df.empty or oth.empty:
        return pd.DataFrame()
    j = oth.join(ref_df.add_suffix("_ref"), how="left")
    for m in metrics:
        j[f"diff_abs_{m}"] = j[m] - j[f"{m}_ref"]
        j[f"diff_rel_{m}"] = j[f"diff_abs_{m}"] / j[f"{m}_ref"]
    j["categorie_reference"] = ref
    return j.reset_index()


def rmse_nan(a: np.ndarray, b: np.ndarray) -> tuple[float, float, int]:
    """RMSE et corrélation de Pearson sur les positions communes non manquantes."""
    m = ~np.isnan(a) & ~np.isnan(b)
    n = int(m.sum())
    if n == 0:
        return np.nan, np.nan, 0
    d = a[m] - b[m]
    rmse = float(np.sqrt(np.mean(d ** 2)))
    if n > 2 and np.std(a[m]) > 0 and np.std(b[m]) > 0:
        corr = float(np.corrcoef(a[m], b[m])[0, 1])
    else:
        corr = np.nan
    return rmse, corr, n


# --------------------------------------------------------------------------- graphiques
def _xticks(ax, xticklabels):
    if xticklabels is not None:
        ax.set_xticks(list(xticklabels.keys()))
        ax.set_xticklabels(list(xticklabels.values()))


def plot_profile(stats: pd.DataFrame, x: str, series: str | None, title: str, sub: str, name: str,
                 ylabel: str, xlabel: str, ref1: bool = False, xticklabels: dict | None = None) -> None:
    """Courbes moyennes avec bandes P25-P75 / P10-P90 selon la lisibilité."""
    if stats.empty:
        return
    groups = [(None, stats)] if series is None else list(stats.groupby(series, sort=True))
    if series in ("vacances", "vacances_semaine"):
        rank = {c: i for i, c in enumerate(vac_order(stats[series]))}
        groups.sort(key=lambda kv: rank.get(str(kv[0][0] if isinstance(kv[0], tuple) else kv[0]), len(rank)))
    ns = len(groups)
    cmap = plt.get_cmap("tab10" if ns <= 10 else "tab20")
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for i, (key, sdf) in enumerate(groups):
        sdf = sdf.sort_values(x)
        c = cmap(i % cmap.N)
        lab = "moyenne" if key is None else str(key[0] if isinstance(key, tuple) else key)
        ax.plot(sdf[x], sdf["moyenne"], color=c, lw=1.8, label=f"{lab} (n={int(sdf['n_obs'].sum())})")
        if ns <= BAND_50_MAX_SERIES:
            ax.fill_between(sdf[x], sdf["p25"], sdf["p75"], color=c, alpha=0.18, lw=0)
        if ns <= BAND_80_MAX_SERIES:
            ax.fill_between(sdf[x], sdf["p10"], sdf["p90"], color=c, alpha=0.08, lw=0)
    if ref1:
        ax.axhline(1.0, color="black", ls="--", lw=0.9)
    _xticks(ax, xticklabels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    if series is None:
        ax.legend(fontsize=7, loc="best")
    else:
        ax.legend(fontsize=7, ncol=2 if ns > 12 else 1, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                  title=series, title_fontsize=7, frameon=False)
    bands = []
    if ns <= BAND_50_MAX_SERIES:
        bands.append("P25-P75")
    if ns <= BAND_80_MAX_SERIES:
        bands.append("P10-P90")
    fig.text(0.01, -0.02, "Bandes : " + (", ".join(bands) if bands else "aucune (trop de courbes)")
             + " ; n = observations préagrégées", fontsize=7)
    save_fig(fig, sub, name)


def plot_lines(pivot: pd.DataFrame, title: str, sub: str, name: str, xlabel: str, ylabel: str,
               ref1: bool = False, xticklabels: dict | None = None) -> None:
    """Une courbe par colonne du tableau croisé."""
    if pivot.empty:
        return
    nc = pivot.shape[1]
    cmap = plt.get_cmap("tab10" if nc <= 10 else "tab20")
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for i, col in enumerate(pivot.columns):
        ax.plot(pivot.index, pivot[col], lw=1.4, marker=".", ms=3, color=cmap(i % cmap.N), label=str(col))
    if ref1:
        ax.axhline(1.0, color="black", ls="--", lw=0.9)
    _xticks(ax, xticklabels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2 if nc > 6 else 1)
    save_fig(fig, sub, name)


def plot_box(df: pd.DataFrame, cat: str, value: str, title: str, sub: str, name: str, ylabel: str,
             order: list | None = None, ref1: bool = False) -> None:
    """Boxplots (moustaches P5-P95) de `value` par catégorie."""
    d = df[df[value].notna()]
    cats = order if order is not None else sorted(d[cat].dropna().unique(), key=str)
    data, labels = [], []
    for c in cats:
        vals = d.loc[d[cat] == c, value].values
        if len(vals):
            data.append(vals)
            labels.append(f"{c}\n(n={len(vals)})")
    if not data:
        return
    longest = max(len(lab.split("\n")[0]) for lab in labels)
    rotate = len(labels) > 8 or (len(labels) > 4 and longest > 10)
    fig, ax = plt.subplots(figsize=(max(8, (0.55 if len(data) > 20 else 1.1) * len(data) + 3), 5.5))
    ax.boxplot(data, whis=(5, 95), showfliers=True, flierprops={"markersize": 2, "alpha": 0.4})
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=35 if rotate else 0, ha="right" if rotate else "center",
                       rotation_mode="anchor", fontsize=7)
    if ref1:
        ax.axhline(1.0, color="black", ls="--", lw=0.9)
    ax.set_ylabel(ylabel)
    ax.set_title(title + "\n(boîte P25-P75, médiane, moustaches P5-P95)", fontsize=10)
    ax.grid(alpha=0.3, axis="y")
    save_fig(fig, sub, name)


def plot_heatmap(mat: pd.DataFrame, title: str, sub: str, name: str, xlabel: str, cbar: str,
                 center: float | None = None, ylabels: list[str] | None = None,
                 xticklabels: list[str] | None = None) -> None:
    """Heatmap d'un tableau (lignes x colonnes)."""
    if mat.empty:
        return
    vals = mat.values.astype(float)
    fig_h = max(5, 0.085 * mat.shape[0] + 2)
    fig, ax = plt.subplots(figsize=(12, fig_h))
    norm, cmap = None, "viridis"
    if center is not None:
        vmin, vmax = np.nanmin(vals), np.nanmax(vals)
        if vmin < center < vmax:
            norm, cmap = TwoSlopeNorm(vcenter=center, vmin=vmin, vmax=vmax), "RdBu_r"
    im = ax.imshow(vals, aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(ylabels if ylabels is not None else [str(i) for i in mat.index],
                       fontsize=4 if mat.shape[0] > 40 else 7)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(xticklabels if xticklabels is not None else [str(c) for c in mat.columns], fontsize=7)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label=cbar, fraction=0.03)
    save_fig(fig, sub, name)


def plot_matrix(mat: pd.DataFrame, title: str, sub: str, name: str, fmt: str = "{:.3f}") -> None:
    """Matrice annotée (corrélations / RMSE entre années)."""
    if mat.empty:
        return
    fig, ax = plt.subplots(figsize=(1.1 * mat.shape[1] + 3, 0.9 * mat.shape[0] + 2))
    im = ax.imshow(mat.values.astype(float), cmap="viridis")
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels([str(c) for c in mat.columns])
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels([str(i) for i in mat.index])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            if pd.notna(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8, color="white")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04)
    save_fig(fig, sub, name)


# --------------------------------------------------------------------------- chargement
def parse_time(s: pd.Series) -> pd.Series:
    """Convertit t_1h en horodate locale Europe/Paris naïve."""
    t = s
    if not pd.api.types.is_datetime64_any_dtype(t):
        try:
            t = pd.to_datetime(t, errors="raise")
        except (ValueError, TypeError):
            t = pd.to_datetime(t, errors="coerce", utc=True)
    if isinstance(t.dtype, pd.DatetimeTZDtype):
        t = t.dt.tz_convert("Europe/Paris").dt.tz_localize(None)
    return t


def load_measures(path: Path, years: list[int]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Charge une seule fois le parquet, filtre périmètre et années, prépare les colonnes."""
    names = pq.read_schema(path).names
    req = ["iu_ac", "libelle", "t_1h", "k", "etat_barre"]
    miss = [c for c in req if c not in names]
    if miss:
        sys.exit(f"Colonnes absentes du parquet : {miss}")
    raw = pd.read_parquet(path, columns=req)
    info: dict = {"lignes_fichier": len(raw)}
    lib = raw["libelle"].astype(str)
    peri = lib.str.startswith(("PI_", "PE_")).values
    info["lignes_hors_perimetre_PI_PE"] = int((~peri).sum())
    raw = raw.loc[peri]
    t = parse_time(raw["t_1h"])
    info["t_1h_non_interpretable"] = int(t.isna().sum())
    ts = t - pd.Timedelta(hours=1)
    dt = ts.dt.normalize()
    keep = dt.dt.year.isin(years).values
    raw, ts, dt = raw.loc[keep], ts.loc[keep], dt.loc[keep]
    info["lignes_periode_etudiee"] = len(raw)

    dup_all = raw.duplicated(["iu_ac", "t_1h"], keep=False)
    info["doublons_iu_ac_t1h_lignes_concernees"] = int(dup_all.sum())
    info["doublons_iu_ac_t1h_lignes_excedentaires"] = int(raw.duplicated(["iu_ac", "t_1h"]).sum())
    info["doublons_iu_ac_t1h_couples_distincts"] = int(raw.loc[dup_all, ["iu_ac", "t_1h"]].drop_duplicates().shape[0])
    dup_year = pd.DataFrame({
        "annee": dt.dt.year.values, "lignes_en_doublon": dup_all.values,
        "lignes_excedentaires": raw.duplicated(["iu_ac", "t_1h"]).values,
    }).groupby("annee").sum().reset_index()

    eb_num = pd.to_numeric(raw["etat_barre"], errors="coerce")
    if eb_num.notna().any():
        is_open = eb_num.eq(1).values
    else:
        is_open = raw["etat_barre"].astype(str).str.strip().str.lower().isin({"1", "ouvert", "open", "true"}).values
    k = pd.to_numeric(raw["k"], errors="coerce").astype("float64").values
    libv = raw["libelle"].astype(str).values
    df = pd.DataFrame({
        "iu_ac": raw["iu_ac"].values,
        "libelle": libv,
        "sens": np.where(pd.Series(libv).str.startswith("PI_").values, "PI", "PE"),
        "ts": ts.values,
        "date": dt.values,
        "etat_barre": raw["etat_barre"].values,
        "is_open": is_open,
        "k": k,
    })
    df["hour"] = df["ts"].dt.hour
    df["annee"] = df["date"].dt.year
    df["mois"] = df["date"].dt.month
    df["k_valid"] = df["is_open"] & df["k"].notna()

    arcs = df.groupby("iu_ac").agg(libelle=("libelle", "first"), n_libelles=("libelle", "nunique"),
                                   sens=("sens", "first"))
    arcs = arcs.sort_values(["sens", "libelle"])
    df = df.drop(columns="libelle")
    info["troncons_PI"] = int((arcs["sens"] == "PI").sum())
    info["troncons_PE"] = int((arcs["sens"] == "PE").sum())
    info["troncons_avec_plusieurs_libelles"] = int((arcs["n_libelles"] > 1).sum())
    info["lignes_ouvertes_etat_barre_1"] = int(df["is_open"].sum())
    info["lignes_ouvertes_k_valide"] = int(df["k_valid"].sum())
    info["lignes_ouvertes_k_manquant"] = int((df["is_open"] & df["k"].isna()).sum())
    return df, arcs, {"info": info, "dup_year": dup_year}


def _to_bool(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False).astype(bool)
    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).ne(0)
    t = s.astype(str).map(_norm_txt)
    false_set = {"", "0", "false", "faux", "non", "no", "n", "f", "nan", "none", "0.0"}
    return ~t.isin(false_set) & s.notna()


def _is_boolish(s: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(s):
        return True
    vals = set(s.dropna().astype(str).map(_norm_txt).unique())
    return vals <= {"0", "1", "true", "false", "vrai", "faux", "oui", "non", "0.0", "1.0", "o", "n", "yes", "no"}


def load_calendar(path: Path, date_col: str | None, vac_col: str | None,
                  ferie_col: str | None) -> tuple[pd.DataFrame, dict]:
    """Charge le calendrier journalier et détecte dynamiquement les colonnes date/vacances/férié."""
    cal = pd.read_csv(path, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False,
                      na_values=[""])
    norm = {c: _norm_txt(c) for c in cal.columns}

    def pick(pref, cands):
        return pref if pref else (cands[0] if cands else None)

    date_c = pick(date_col, [c for c, n in norm.items() if n in ("date", "jour", "day")]
                  + [c for c, n in norm.items() if "date" in n])
    if date_c is None:
        sys.exit(f"Colonne date introuvable dans le calendrier : {list(cal.columns)} (utiliser --cal-date-col)")
    vac_c = pick(vac_col, [VAC_COL] if VAC_COL in cal.columns else [])
    fer_cands = [c for c, n in norm.items() if "ferie" in n and c != date_c]
    fer_cands.sort(key=lambda c: 0 if _is_boolish(cal[c]) else 1)
    fer_c = pick(ferie_col, fer_cands)

    raw_dates = cal[date_c].astype("string").str.strip()
    out = pd.DataFrame({"date": pd.to_datetime(raw_dates, format="%d/%m/%Y", errors="coerce")})
    if vac_c is None:
        sys.exit(f"Colonne {VAC_COL} introuvable dans le calendrier : {list(cal.columns)}")
    # Catégories officielles type_sem_vacances conservées telles quelles (aucun reclassement).
    out["vacances"] = cal[vac_c].astype("string").str.strip().astype(object).values
    if fer_c is None:
        out["ferie"] = UNKNOWN
    else:
        out["ferie"] = np.where(_to_bool(cal[fer_c]).values, "ferie", "non_ferie")
    bad_mask = out["date"].isna()
    n_bad = int(bad_mask.sum())
    invalid = pd.DataFrame({"ligne_csv": cal.index[bad_mask.values] + 2,
                            "valeur_brute": raw_dates[bad_mask.values].fillna("<vide>").values})
    if n_bad:
        print(f"   ATTENTION : {n_bad} date(s) invalide(s) au format JJ/MM/AAAA dans le calendrier "
              f"(listées dans 00_qualite/calendrier_dates_invalides.csv) ; exclues de la jointure.")
    dup_mask = out["date"].notna() & out["date"].duplicated(keep=False)
    dup_dates = out.loc[dup_mask, "date"]
    n_dup = int(out.loc[out["date"].notna(), "date"].duplicated().sum())
    if n_dup:
        lst = sorted({str(x.date()) for x in dup_dates})
        sys.exit(f"Calendrier invalide : {n_dup} date(s) dupliquée(s) ({len(lst)} distinctes) : {lst[:50]}")
    missing_raw = {f"brut:{c}": int(cal[c].isna().sum()) for c in cal.columns}
    out = out[~bad_mask].set_index("date").sort_index()
    missing_derived = {f"derive:{c}": int(out[c].isna().sum()) for c in ("vacances", "ferie")}
    info = {"colonne_date": date_c, "colonne_vacances": vac_c, "colonne_ferie": fer_c,
            "colonnes_disponibles": list(cal.columns), "format_date": "%d/%m/%Y", "separateur": ";",
            "n_lignes_calendrier": len(cal), "n_dates_valides": len(out),
            "dates_invalides": n_bad, "dates_dupliquees": n_dup,
            "premiere_date": str(out.index.min().date()) if len(out) else None,
            "derniere_date": str(out.index.max().date()) if len(out) else None,
            "_invalides": invalid, "_manquants": {**missing_raw, **missing_derived}}
    return out, info


def section_calendar_quality(traffic_dates: pd.Series, cal: pd.DataFrame, cal_info: dict) -> None:
    """Diagnostic de la jointure calendrier (00_qualite)."""
    sub = "00"
    days = pd.Series(pd.to_datetime(traffic_dates.dropna().unique())).sort_values()
    assoc = days.isin(cal.index)
    n, n_ok = len(days), int(assoc.sum())
    resume = {
        "n_dates_calendrier_lignes": cal_info["n_lignes_calendrier"],
        "n_dates_calendrier_valides": cal_info["n_dates_valides"],
        "date_min_calendrier": cal_info["premiere_date"],
        "date_max_calendrier": cal_info["derniere_date"],
        "n_dates_invalides": cal_info["dates_invalides"],
        "n_dates_dupliquees": cal_info["dates_dupliquees"],
        "n_journees_trafic": n,
        "n_journees_associees": n_ok,
        "part_journees_associees": n_ok / n if n else np.nan,
        "n_journees_non_associees": n - n_ok,
        "part_journees_non_associees": (n - n_ok) / n if n else np.nan,
    }
    non_assoc = pd.DataFrame({"date": days[~assoc].dt.strftime("%Y-%m-%d").values})
    manq = pd.DataFrame(list(cal_info["_manquants"].items()), columns=["variable", "n_manquants"])
    cal_cols = [c for c in ("vacances", "ferie") if c in cal.columns]
    jt = cal.reindex(days.values)[cal_cols]
    manq_join = pd.DataFrame({"variable": [f"apres_jointure:{c}" for c in cal_cols],
                              "n_manquants": [int(jt[c].isna().sum()) for c in cal_cols]})
    manq = pd.concat([manq, manq_join], ignore_index=True)
    save_csv(pd.DataFrame(list(resume.items()), columns=["indicateur", "valeur"]), sub, "calendrier_jointure_resume")
    save_csv(non_assoc, sub, "calendrier_journees_non_associees")
    save_csv(cal_info["_invalides"], sub, "calendrier_dates_invalides")
    save_csv(manq, sub, "calendrier_valeurs_manquantes")
    print("   Jointure calendrier : " + ", ".join(f"{k}={v}" for k, v in resume.items()))
    rep("00 - JOINTURE CALENDRIER", resume)
    rep("00 - JOURNEES DE TRAFIC NON ASSOCIEES AU CALENDRIER",
        ", ".join(non_assoc["date"]) if len(non_assoc) else "aucune")
    rep("00 - DATES INVALIDES DU CALENDRIER", cal_info["_invalides"] if n_bad_ok(cal_info) else "aucune")
    rep("00 - VALEURS MANQUANTES DES VARIABLES CALENDAIRES", manq)


def n_bad_ok(cal_info: dict) -> bool:
    return bool(cal_info["dates_invalides"])


def vac_order(values: pd.Series) -> list:
    """Catégories présentes, dans l'ordre chronologique officiel puis catégories inattendues."""
    present = set(pd.Series(values).dropna().astype(str))
    return [c for c in VAC_ORDER if c in present] + sorted(present - set(VAC_ORDER))


def section_vacation_counts(cal: pd.DataFrame, traffic_dates: np.ndarray, L: dict) -> None:
    """Effectifs par catégorie type_sem_vacances et par année, avant / après filtres de qualité (00_qualite)."""
    sub = "00"
    tdays = pd.DatetimeIndex(pd.to_datetime(traffic_dates)).unique()
    tcal = cal.reindex(tdays)
    stages = [
        ("calendrier_complet", cal.index, cal["vacances"].fillna(UNKNOWN)),
        ("journees_trafic_avant_filtres", tdays, tcal["vacances"].fillna(UNKNOWN)),
        ("journees_avec_heure_reseau_retenue",
         pd.DatetimeIndex(L["daily_all"].loc[L["daily_all"]["n_heures_valides"] > 0, "date"]),
         L["daily_all"].loc[L["daily_all"]["n_heures_valides"] > 0, "vacances"]),
        ("journees_couverture_suffisante_apres_filtres", pd.DatetimeIndex(L["daily"]["date"]), L["daily"]["vacances"]),
    ]
    rows = []
    for name, idx, cats in stages:
        t = pd.DataFrame({"annee": idx.year, "categorie": np.asarray(cats)}).value_counts(dropna=False).rename("n_jours")
        rows.append(t.reset_index().assign(etape=name))
    hh = L["hourly"].groupby(["annee", "vacances"]).size().rename("n_heures_reseau").reset_index()
    rows.append(hh.rename(columns={"vacances": "categorie"}).assign(etape="heures_reseau_retenues"))
    long = pd.concat(rows, ignore_index=True).reindex(
        columns=["etape", "annee", "categorie", "n_jours", "n_heures_reseau"])
    save_csv(long, sub, "calendrier_effectifs_categorie_vacances_par_annee")
    for name, *_ in stages:
        piv = (long[long["etape"] == name].pivot_table(index="annee", columns="categorie", values="n_jours",
                                                       aggfunc="sum", fill_value=0))
        piv = piv[vac_order(pd.Series(piv.columns))]
        rep(f"00 - EFFECTIFS type_sem_vacances PAR ANNEE - {name}", piv.reset_index())

    present_all = set(cal["vacances"].dropna().astype(str))
    present_per = set(tcal["vacances"].dropna().astype(str))
    rows = []
    for scope, present in (("calendrier_complet", present_all), ("periode_etudiee", present_per)):
        for c in sorted(present - set(VAC_ORDER)):
            rows.append({"perimetre": scope, "categorie": c, "statut": "inattendue"})
        for c in VAC_ORDER:
            if c not in present:
                rows.append({"perimetre": scope, "categorie": c, "statut": "manquante"})
    anom = pd.DataFrame(rows, columns=["perimetre", "categorie", "statut"])
    save_csv(anom, sub, "calendrier_categories_vacances_inattendues_ou_manquantes")
    if len(anom):
        print("   ATTENTION catégories type_sem_vacances inattendues / manquantes (non reclassées) :")
        for r in anom.itertuples():
            print(f"     - {r.perimetre} : {r.categorie} ({r.statut})")
    rep("00 - CATEGORIES type_sem_vacances INATTENDUES OU MANQUANTES (aucun reclassement)",
        anom if len(anom) else "aucune")


def add_calendar(df: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Jointure calendrier sur `date` (date civile de t_1h - 1 h) et variables temporelles."""
    out = df.merge(cal, left_on="date", right_index=True, how="left")
    for col in ("vacances", "ferie"):
        if col in out.columns:
            out[col] = out[col].fillna(UNKNOWN)
    d = out["date"]
    out["dow"] = d.dt.day_of_week
    out["jour_semaine"] = out["dow"].map(DOW_NAMES)
    out["annee"] = d.dt.year
    out["mois"] = d.dt.month
    iso = d.dt.isocalendar()
    out["iso_annee"] = iso["year"].astype(int).values
    out["iso_semaine"] = iso["week"].astype(int).values
    return out


# --------------------------------------------------------------------------- préagrégations
def network_hourly(arc_hour: pd.DataFrame, n_ref, min_cov: float, by: str | None = None) -> pd.DataFrame:
    """Moyenne spatiale non pondérée des tronçons par heure (option : par sens).

    Couverture spatiale = tronçons valides du dénominateur (colonne `in_panel`) / taille du dénominateur.
    """
    keys = ([by] if by else []) + ["ts"]
    g = arc_hour.groupby(keys, observed=True).agg(k=("k", "mean"), n_arcs=("k", "size"),
                                                  n_arcs_denominateur=("in_panel", "sum"),
                                                  n_meas=("n_meas", "sum")).reset_index()
    ref = g[by].map(n_ref) if by else n_ref
    g["n_arcs_attendus"] = ref
    g["coverage"] = g["n_arcs_denominateur"] / ref
    return g[g["coverage"] >= min_cov].reset_index(drop=True)


def _period_stats(h: pd.DataFrame, ext: pd.DataFrame, keep: pd.DataFrame, keys: list[str], thr: float) -> pd.DataFrame:
    """Statistiques d'une maille : k moyen des heures réseau retenues et couverture temporelle directe."""
    obs = h.groupby(keys).agg(k=("k", "mean"), n_heures_valides=("k", "size"), n_meas=("n_meas", "sum"),
                              coverage=("coverage", "mean"))
    exp = ext.groupby(keys).agg(n_heures_attendues=("n_heures_attendues", "sum"), n_jours=("date", "size"),
                                debut=("date", "min"))
    t = exp.join(obs, how="left").reset_index().merge(keep[keys].drop_duplicates(), on=keys, how="inner")
    t["n_heures_valides"] = t["n_heures_valides"].fillna(0).astype(int)
    t["n_meas"] = t["n_meas"].fillna(0).astype(int)
    t["couverture_temporelle"] = t["n_heures_valides"] / t["n_heures_attendues"]
    t = t.rename(columns={"coverage": "couverture_spatiale_moy"})
    t["coverage"] = t["couverture_spatiale_moy"]
    t["complet"] = t["couverture_temporelle"] >= thr
    return t


def build_levels(hourly: pd.DataFrame, cal: pd.DataFrame, p) -> dict:
    """Niveaux heure / jour / semaine ISO / mois / année, couvertures et coefficients.

    La couverture temporelle de chaque période est calculée directement (heures réseau retenues / heures
    attendues) ; la validité d'une période ne dépend pas de celle des jours qui la composent.
    """
    y0, y1 = min(p.years), max(p.years)
    ext = add_calendar(pd.DataFrame({"date": pd.date_range(f"{y0 - 2}-12-29", f"{y1 + 2}-01-03", freq="D")}), cal)
    ext["n_heures_attendues"] = expected_hours(ext["date"])
    keep = ext[ext["annee"].isin(p.years)]

    h = add_calendar(hourly.assign(date=hourly["ts"].dt.normalize(), hour=hourly["ts"].dt.hour), cal)
    day = add_calendar(_period_stats(h, ext, keep, ["date"], p.min_cov_day), cal)
    h = h.merge(day[["date", "k", "complet"]].rename(columns={"k": "k_jour", "complet": "jour_complet"}),
                on="date", how="left")
    h["coef"] = np.where(h["jour_complet"], h["k"] / h["k_jour"], np.nan)

    d = day[day["complet"] & day["k"].notna()].copy()
    wk = _period_stats(h, ext, keep, ["iso_annee", "iso_semaine"], p.min_cov_week)
    d = d.merge(wk[["iso_annee", "iso_semaine", "k", "complet"]].rename(
        columns={"k": "k_semaine", "complet": "semaine_complete"}), on=["iso_annee", "iso_semaine"], how="left")
    d["coef"] = np.where(d["semaine_complete"], d["k"] / d["k_semaine"], np.nan)

    yi = _period_stats(h, ext, keep, ["iso_annee"], p.min_cov_year)
    wk = wk.merge(yi[["iso_annee", "k", "complet"]].rename(columns={"k": "k_annee_iso", "complet": "annee_complete"}),
                  on="iso_annee", how="left")
    wk["coef"] = np.where(wk["complet"] & wk["annee_complete"], wk["k"] / wk["k_annee_iso"], np.nan)
    d = d.merge(yi[["iso_annee", "k", "complet"]].rename(columns={"k": "k_annee_iso", "complet": "annee_iso_complete"}),
                on="iso_annee", how="left")
    d["coef_annee"] = np.where(d["annee_iso_complete"], d["k"] / d["k_annee_iso"], np.nan)

    mo = _period_stats(h, ext, keep, ["annee", "mois"], p.min_cov_month)
    yc = _period_stats(h, ext, keep, ["annee"], p.min_cov_year)
    mo = mo.merge(yc[["annee", "k", "complet"]].rename(columns={"k": "k_annee", "complet": "annee_complete"}),
                  on="annee", how="left")
    mo["coef"] = np.where(mo["complet"] & mo["annee_complete"], mo["k"] / mo["k_annee"], np.nan)
    wk = wk[wk["k"].notna()].reset_index(drop=True)
    mo = mo[mo["k"].notna()].reset_index(drop=True)
    return {"hourly": h, "daily_all": day, "daily": d, "weekly": wk, "monthly": mo,
            "year_iso": yi, "year_civil": yc}


# --------------------------------------------------------------------------- 00 qualité
def section_quality(df: pd.DataFrame, arcs: pd.DataFrame, load: dict) -> None:
    sub = "00"
    n_arcs = len(arcs)
    dmin, dmax = df["date"].min(), df["date"].max()
    all_dates = pd.date_range(dmin, dmax, freq="D")
    aggs = dict(n_lignes=("k_valid", "size"), n_ouvert=("is_open", "sum"), n_k_valide=("k_valid", "sum"))

    dd = pd.Series(all_dates)
    exp_ym = (pd.DataFrame({"annee": dd.dt.year, "mois": dd.dt.month, "h": expected_hours(dd)})
              .groupby(["annee", "mois"])["h"].sum() * n_arcs).rename("n_attendu")
    ym = df.groupby(["annee", "mois"]).agg(**aggs).join(exp_ym, how="outer").fillna(0).reset_index()
    ym["couverture_k"] = ym["n_k_valide"] / ym["n_attendu"]
    ym["part_lignes_ouvertes"] = ym["n_ouvert"] / ym["n_lignes"]
    save_csv(ym, sub, "couverture_par_annee_mois")
    yr = ym.groupby("annee")[["n_lignes", "n_ouvert", "n_k_valide", "n_attendu"]].sum().reset_index()
    yr["couverture_k"] = yr["n_k_valide"] / yr["n_attendu"]
    save_csv(yr, sub, "couverture_par_annee")
    piv = ym.pivot(index="annee", columns="mois", values="couverture_k")
    plot_heatmap(piv, "Couverture k valide (ouvert) par année x mois", sub, "couverture_annee_mois_heatmap",
                 "mois", "couverture")

    dy = df.groupby("date").agg(**aggs).reindex(all_dates, fill_value=0)
    dy.index.name = "date"
    dy = dy.reset_index()
    dy["n_attendu"] = n_arcs * expected_hours(dy["date"])
    dy["couverture_k"] = dy["n_k_valide"] / dy["n_attendu"]
    save_csv(dy, sub, "couverture_journaliere")
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.plot(dy["date"], dy["couverture_k"], lw=0.7)
    ax.set_ylim(0, 1.05)
    ax.set_title("Couverture journalière (mesures k valides / attendues)")
    ax.set_ylabel("couverture")
    ax.grid(alpha=0.3)
    save_fig(fig, sub, "couverture_journaliere")

    hr = df.groupby("hour").agg(**aggs).reset_index()
    hr["n_attendu"] = n_arcs * len(all_dates)
    hr["couverture_k"] = hr["n_k_valide"] / hr["n_attendu"]
    save_csv(hr, sub, "couverture_par_heure_du_jour")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(hr["hour"], hr["couverture_k"])
    ax.set_xlabel("heure (t_1h - 1 h)")
    ax.set_ylabel("couverture")
    ax.set_title("Couverture par heure du jour")
    ax.grid(alpha=0.3, axis="y")
    save_fig(fig, sub, "couverture_par_heure_du_jour")

    full_ts = pd.date_range(dmin, dmax + pd.Timedelta(hours=23), freq="h")
    per_ts = df[df["k_valid"]].groupby("ts")["iu_ac"].nunique().reindex(full_ts, fill_value=0)
    dist = per_ts.value_counts().sort_index().rename_axis("n_troncons_valides").reset_index(name="n_heures")
    save_csv(dist, sub, "distribution_troncons_valides_par_heure")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(dist["n_troncons_valides"], dist["n_heures"], width=1.0)
    ax.set_xlabel("nombre de tronçons avec k valide")
    ax.set_ylabel("nombre d'heures")
    ax.set_title(f"Tronçons valides par heure (référence : {n_arcs} tronçons)")
    save_fig(fig, sub, "distribution_troncons_valides_par_heure")

    ar = df.groupby("iu_ac").agg(**aggs, premiere_heure=("ts", "min"), derniere_heure=("ts", "max"))
    ar = arcs.join(ar)
    ar["n_attendu"] = int(expected_hours(dd).sum())
    ar["couverture_k"] = ar["n_k_valide"] / ar["n_attendu"]
    ar = ar.reset_index()
    save_csv(ar, sub, "couverture_par_troncon")
    srt = ar.sort_values("couverture_k")
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(range(len(srt)), srt["couverture_k"], color=np.where(srt["sens"] == "PI", "tab:blue", "tab:orange"))
    ax.set_xlabel("tronçons triés (bleu PI, orange PE)")
    ax.set_ylabel("couverture")
    ax.set_title("Couverture k valide par tronçon")
    save_fig(fig, sub, "couverture_par_troncon")

    ebc = df["etat_barre"].value_counts(dropna=False).rename_axis("etat_barre").reset_index(name="n_lignes")
    save_csv(ebc, sub, "repartition_etat_barre")
    ko = df.loc[df["is_open"], "k"]
    kdesc = pd.DataFrame({"statistique": ["n", "n_manquant", "n_negatif", "n_sup_100", "moyenne", "min", "p01",
                                          "p50", "p99", "max"],
                          "valeur": [len(ko), int(ko.isna().sum()), int((ko < 0).sum()), int((ko > 100).sum()),
                                     ko.mean(), ko.min(), ko.quantile(0.01), ko.median(), ko.quantile(0.99), ko.max()]})
    save_csv(kdesc, sub, "k_resume_arcs_ouverts")
    dup = pd.DataFrame([{"indicateur": k, "valeur": v} for k, v in load["info"].items() if k.startswith("doublons")])
    save_csv(dup, sub, "doublons_iu_ac_t1h")
    save_csv(load["dup_year"], sub, "doublons_iu_ac_t1h_par_annee")
    save_csv(pd.DataFrame(list(load["info"].items()), columns=["indicateur", "valeur"]), sub, "effectifs_chargement")

    rep("00 - EFFECTIFS DE CHARGEMENT", load["info"])
    rep("00 - COUVERTURE PAR ANNEE", yr)
    rep("00 - DOUBLONS (iu_ac, t_1h) PAR ANNEE (non supprimés)", load["dup_year"])
    rep("00 - REPARTITION etat_barre", ebc)
    rep("00 - RESUME k (arcs ouverts)", kdesc)


def section_completeness(L: dict, p, denom_label: str) -> None:
    sub = "00"
    rows = []
    for name, key, thr in (("jours", "daily_all", p.min_cov_day), ("semaines_iso", "weekly", p.min_cov_week),
                           ("mois", "monthly", p.min_cov_month), ("annees_iso", "year_iso", p.min_cov_year),
                           ("annees_civiles", "year_civil", p.min_cov_year)):
        t = L[key]
        rows.append({"niveau": name, "seuil_couverture_temporelle": thr, "n_periodes": len(t),
                     "n_couverture_suffisante": int(t["complet"].sum()),
                     "n_couverture_insuffisante": int((~t["complet"]).sum()),
                     "n_heures_valides": int(t["n_heures_valides"].sum()),
                     "n_heures_attendues": int(t["n_heures_attendues"].sum()),
                     "couverture_temporelle_min": t["couverture_temporelle"].min(),
                     "couverture_temporelle_mediane": t["couverture_temporelle"].median(),
                     "couverture_spatiale_moy": t["couverture_spatiale_moy"].mean()})
    h = L["hourly"]
    rows.insert(0, {"niveau": "heures_reseau_retenues", "seuil_couverture_temporelle": np.nan,
                    "n_periodes": len(h), "n_heures_valides": len(h),
                    "couverture_spatiale_moy": h["coverage"].mean()})
    tab = pd.DataFrame(rows)
    save_csv(tab, sub, "couverture_temporelle_et_spatiale_par_maille")
    rep("00 - DENOMINATEUR SPATIAL", denom_label)
    save_csv(L["daily_all"], sub, "niveau_journalier_reseau_tous_jours")
    save_csv(L["year_iso"], sub, "niveau_annee_iso")
    save_csv(L["year_civil"], sub, "niveau_annee_civile")
    rep("00 - PERIODES COMPLETES / INCOMPLETES (niveau réseau)", tab)
    rep("00 - ANNEES ISO", L["year_iso"])
    rep("00 - ANNEES CIVILES", L["year_civil"])


# --------------------------------------------------------------------------- 01 horaire
HOUR_TICKS = {h: str(h) for h in range(0, 24, 2)}
DOW_TICKS = dict(enumerate(DOW_SHORT))


def section_hourly(L: dict) -> None:
    sub = "01"
    h = L["hourly"]
    decs = [None, "jour_semaine", "annee", "mois", "vacances", "ferie"]
    for value, tag, ylab, ref1 in (("k", "absolu", "occupation k moyenne (%)", False),
                                   ("coef", "normalise", "coefficient horaire (k_h / k_jour)", True)):
        for dec in decs:
            st = describe(h, ([dec] if dec else []) + ["hour"], value)
            name = f"horaire_{tag}_par_{dec or 'ensemble'}"
            save_csv(st, sub, name)
            plot_profile(st, "hour", dec, f"Profil horaire {tag} - par {dec or 'ensemble'}", sub, name,
                         ylab, "heure (t_1h - 1 h)", ref1, HOUR_TICKS)
            if dec == "jour_semaine" and value == "coef":
                rep("01 - PROFIL HORAIRE NORMALISE PAR JOUR DE SEMAINE (extrait)",
                    st[["jour_semaine", "hour", "n_obs", "moyenne", "ecart_type", "cv", "p25", "p75"]], 168)
    for dow in range(7):
        hd = h[h["dow"] == dow]
        for dec in ("annee", "mois", "vacances", "ferie"):
            st = describe(hd, [dec, "hour"], "coef")
            name = f"horaire_normalise_{DOW_NAMES[dow]}_par_{dec}"
            save_csv(st, sub, name)
            plot_profile(st, "hour", dec, f"Profil horaire normalisé - {DOW_NAMES[dow]} - par {dec}", sub, name,
                         "coefficient horaire", "heure (t_1h - 1 h)", True, HOUR_TICKS)


# --------------------------------------------------------------------------- 02 journalier
def section_daily(L: dict) -> None:
    sub = "02"
    d = L["daily"]
    save_csv(d, sub, "niveau_journalier_reseau_jours_complets")
    for value, tag, ylab, ref1 in (("k", "absolu", "occupation journalière moyenne (%)", False),
                                   ("coef", "normalise", "coefficient journalier (k_jour / k_semaine)", True)):
        for dec in (None, "annee", "mois", "vacances", "ferie"):
            st = describe(d, ([dec] if dec else []) + ["dow"], value)
            name = f"journalier_{tag}_par_{dec or 'ensemble'}"
            save_csv(st, sub, name)
            plot_profile(st, "dow", dec, f"Profil journalier {tag} - par {dec or 'ensemble'}", sub, name,
                         ylab, "jour de semaine", ref1, DOW_TICKS)
            if dec is None:
                rep(f"02 - PROFIL JOURNALIER {tag.upper()} (ensemble)", st)


# --------------------------------------------------------------------------- 03 hebdo / 04 mensuel
WEEK_TICKS = {w: str(w) for w in range(1, 54, 4)}
MONTH_TICKS = {m: str(m) for m in range(1, 13)}


def section_weekly(L: dict, Ls: dict, years: list[int]) -> None:
    sub = "03"
    wk = L["weekly"]
    save_csv(wk, sub, "niveau_hebdomadaire_reseau")
    for value, tag, ylab, ref1 in (("k", "absolu", "occupation hebdomadaire moyenne (%)", False),
                                   ("coef", "normalise_annee_iso", "k_semaine / k_annee_iso", True)):
        piv = wk.pivot(index="iso_semaine", columns="iso_annee", values=value)
        save_csv(piv, sub, f"hebdo_{tag}_semaine_x_annee_iso", index=True)
        plot_lines(piv, f"Occupation hebdomadaire {tag} par semaine ISO et année ISO", sub,
                   f"hebdo_{tag}_semaine_x_annee_iso", "semaine ISO", ylab, ref1, WEEK_TICKS)
        st = describe(wk, ["iso_semaine"], value)
        save_csv(st, sub, f"hebdo_{tag}_dispersion_par_semaine")
        plot_box(wk, "iso_semaine", value, f"Dispersion hebdomadaire {tag} par n° de semaine", sub,
                 f"hebdo_{tag}_dispersion_par_semaine", ylab, ref1=ref1)
        rep(f"03 - DISPERSION HEBDOMADAIRE {tag.upper()} PAR SEMAINE ISO", st)
    ser = wk.sort_values("debut")
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(ser["debut"], ser["k"], lw=1.2, label="périphérique")
    for s, Lx in Ls.items():
        w2 = Lx["weekly"].sort_values("debut")
        ax.plot(w2["debut"], w2["k"], lw=0.8, alpha=0.8, label=s)
    ax.set_title(f"Évolution chronologique des moyennes hebdomadaires ({min(years)}-{max(years)})")
    ax.set_ylabel("occupation k moyenne (%)")
    ax.grid(alpha=0.3)
    ax.legend()
    save_fig(fig, sub, f"hebdo_chronologie_{min(years)}_{max(years)}")


def section_monthly(L: dict) -> None:
    sub = "04"
    mo = L["monthly"]
    save_csv(mo, sub, "niveau_mensuel_reseau")
    for value, tag, ylab, ref1 in (("k", "absolu", "occupation mensuelle moyenne (%)", False),
                                   ("coef", "normalise_annee_civile", "k_mois / k_annee", True)):
        piv = mo.pivot(index="mois", columns="annee", values=value)
        save_csv(piv, sub, f"mensuel_{tag}_mois_x_annee", index=True)
        plot_lines(piv, f"Occupation mensuelle {tag} par mois et année", sub, f"mensuel_{tag}_mois_x_annee",
                   "mois", ylab, ref1, MONTH_TICKS)
        st = describe(mo, ["mois"], value)
        save_csv(st, sub, f"mensuel_{tag}_dispersion_par_mois")
        plot_box(mo, "mois", value, f"Dispersion mensuelle {tag} par mois", sub,
                 f"mensuel_{tag}_dispersion_par_mois", ylab, ref1=ref1)
        rep(f"04 - DISPERSION MENSUELLE {tag.upper()} PAR MOIS", st)


# --------------------------------------------------------------------------- 05 calendrier
def calendar_weeks(cal: pd.DataFrame) -> pd.DataFrame:
    """Catégorie type_sem_vacances par semaine ISO du calendrier (homogène ou non, sans reclassement)."""
    c = cal[["vacances"]].copy()
    iso = c.index.isocalendar()
    c["iso_annee"] = iso["year"].astype(int).values
    c["iso_semaine"] = iso["week"].astype(int).values
    g = c.groupby(["iso_annee", "iso_semaine"])["vacances"]
    out = pd.DataFrame({"n_jours_calendrier": g.size(), "n_categories": g.nunique(dropna=False),
                        "categories": g.agg(lambda s: "|".join(sorted(s.astype(str).unique())))}).reset_index()
    out["vacances_semaine"] = np.where(out["n_categories"] == 1, out["categories"], None)
    return out


def section_calendar(L: dict, cal: pd.DataFrame) -> None:
    sub = "05"
    d = L["daily"]
    order = vac_order(d["vacances"])
    cw = calendar_weeks(cal)
    wk = L["weekly"].merge(cw, on=["iso_annee", "iso_semaine"], how="left")
    save_csv(wk, sub, "semaines_iso_categorie_vacances")
    hetero = wk[wk["vacances_semaine"].isna()][["iso_annee", "iso_semaine", "categories"]]
    save_csv(hetero, sub, "semaines_iso_categories_heterogenes")
    rep("05 - SEMAINES ISO ETUDIEES A CATEGORIE type_sem_vacances NON HOMOGENE (exclues des stats hebdo par catégorie)",
        hetero if len(hetero) else "aucune")
    wk_order = vac_order(wk["vacances_semaine"])
    for value, tag in (("k", "absolu"), ("coef", "normalise_annee_iso")):
        ylab = "k hebdomadaire (%)" if value == "k" else "k_semaine / k_annee_iso"
        st = describe(wk, ["vacances_semaine"], value)
        save_csv(st, sub, f"hebdo_par_categorie_vacances_{tag}")
        save_csv(diffs_vs_ref(st, [], "vacances_semaine", NO_VAC), sub,
                 f"hebdo_par_categorie_vacances_{tag}_diff_vs_normale")
        plot_box(wk, "vacances_semaine", value, f"Semaines ISO par catégorie de vacances ({tag})", sub,
                 f"hebdo_par_categorie_vacances_{tag}_boxplot", ylab, order=wk_order, ref1=value != "k")
        if value == "k":
            rep("05 - SEMAINES ISO PAR CATEGORIE DE VACANCES (k hebdomadaire)", st)

    for value, tag in (("k", "absolu"), ("coef_annee", "rel_annee_iso")):
        ylab = "k journalier (%)" if value == "k" else "k_jour / k_annee_iso"
        r1 = value != "k"
        st = describe(d, ["vacances"], value)
        save_csv(st, sub, f"vacances_categories_{tag}")
        save_csv(diffs_vs_ref(st, [], "vacances", NO_VAC), sub, f"vacances_categories_{tag}_diff_vs_normale")
        plot_box(d, "vacances", value, f"Jours par catégorie de vacances ({tag})", sub,
                 f"vacances_categories_{tag}_boxplot", ylab, order=order, ref1=r1)
        st2 = describe(d, ["dow", "vacances"], value)
        save_csv(st2, sub, f"vacances_par_jour_semaine_{tag}")
        save_csv(diffs_vs_ref(st2, ["dow"], "vacances", NO_VAC), sub,
                 f"vacances_par_jour_semaine_{tag}_diff_vs_normale")

        st = describe(d, ["ferie"], value)
        save_csv(st, sub, f"ferie_vs_non_ferie_{tag}")
        save_csv(diffs_vs_ref(st, [], "ferie", "non_ferie"), sub, f"ferie_vs_non_ferie_{tag}_diff")
        plot_box(d, "ferie", value, f"Jours fériés / non fériés ({tag})", sub, f"ferie_vs_non_ferie_{tag}_boxplot",
                 ylab, ref1=r1)
        if value == "k":
            rep("05 - VACANCES PAR CATEGORIE (k journalier)", describe(d, ["vacances"], "k"))
            rep("05 - FERIE / NON FERIE (k journalier)", st)

        st = describe(d, ["dow", "ferie"], value)
        st.insert(1, "jour_semaine", st["dow"].map(DOW_NAMES))
        diff = diffs_vs_ref(st.drop(columns="jour_semaine"), ["dow"], "ferie", "non_ferie")
        save_csv(st, sub, f"ferie_par_jour_semaine_{tag}")
        save_csv(diff, sub, f"ferie_par_jour_semaine_{tag}_diff")
        if value == "k":
            rep("05 - FERIE VS NON FERIE A JOUR DE SEMAINE IDENTIQUE (diff)", diff)
        dd = d.assign(js_ferie=d["jour_semaine"] + "|" + d["ferie"].astype(str))
        plot_box(dd, "js_ferie", value, f"Férié / non férié par jour de semaine ({tag})", sub,
                 f"ferie_par_jour_semaine_{tag}_boxplot", ylab, ref1=r1)

        st = describe(d, ["mois", "dow", "vacances"], value)
        save_csv(st, sub, f"vacances_a_mois_et_jour_identiques_{tag}")
        diff = diffs_vs_ref(st, ["mois", "dow"], "vacances", NO_VAC)
        save_csv(diff, sub, f"vacances_a_mois_et_jour_identiques_{tag}_diff_vs_normale")
        if value == "k":
            rep("05 - CATEGORIES DE VACANCES VS NORMALE A JOUR DE SEMAINE IDENTIQUE (diff)",
                diffs_vs_ref(st2, ["dow"], "vacances", NO_VAC))
            rep("05 - CATEGORIES DE VACANCES VS HORS VACANCES A MOIS ET JOUR IDENTIQUES (diff)", diff)


# --------------------------------------------------------------------------- 06 spatial
def _compare_rows(prof: pd.DataFrame, groups: pd.Series, prefix: str) -> pd.DataFrame:
    """Corrélation et RMSE entre le profil de chaque tronçon et le profil moyen de son sens."""
    g = groups.reindex(prof.index)
    ref = prof.groupby(g.values).mean()
    rows = []
    for arc, s in zip(prof.index, g.values):
        rmse, corr, n = rmse_nan(prof.loc[arc].values.astype(float), ref.loc[s].values.astype(float))
        rows.append({"iu_ac": arc, f"{prefix}_corr_sens": corr, f"{prefix}_rmse_sens": rmse, f"{prefix}_n_points": n})
    return pd.DataFrame(rows).set_index("iu_ac")


def section_spatial(arc_hour: pd.DataFrame, arcs: pd.DataFrame, Ls: dict, p) -> None:
    sub = "06"
    order = list(arcs.index)
    ylabels = [f"{arcs.loc[a, 'libelle']}"[:40] for a in order]
    ah = arc_hour.copy()
    ah["date"] = ah["ts"].dt.normalize()
    ah["hour"] = ah["ts"].dt.hour
    ah["dow"] = ah["date"].dt.day_of_week
    ad = ah.groupby(["iu_ac", "date"]).agg(k=("k", "mean"), n_heures=("hour", "nunique"),
                                           n_meas=("n_meas", "sum")).reset_index()
    ad["couverture_temporelle"] = ad["n_heures"] / expected_hours(ad["date"])
    ad["complet"] = ad["couverture_temporelle"] >= p.min_cov_day
    ah = ah.merge(ad[["iu_ac", "date", "k", "complet"]].rename(columns={"k": "k_jour", "complet": "jour_complet"}),
                  on=["iu_ac", "date"], how="left")
    ah["coef"] = np.where(ah["jour_complet"], ah["k"] / ah["k_jour"], np.nan)

    # Semaine ISO par tronçon : couverture temporelle directe (heures valides / heures attendues de la semaine)
    iso_all = ad["date"].dt.isocalendar()
    ad["iso_annee"] = iso_all["year"].astype(int).values
    ad["iso_semaine"] = iso_all["week"].astype(int).values
    ad["k_x_h"] = ad["k"] * ad["n_heures"]
    wdays = pd.DataFrame({"date": pd.date_range(ad["date"].min() - pd.Timedelta(days=6),
                                                ad["date"].max() + pd.Timedelta(days=6), freq="D")})
    wiso = wdays["date"].dt.isocalendar()
    wdays["iso_annee"], wdays["iso_semaine"] = wiso["year"].astype(int).values, wiso["week"].astype(int).values
    wdays["h_att"] = expected_hours(wdays["date"])
    wexp = wdays.groupby(["iso_annee", "iso_semaine"])["h_att"].sum().rename("h_att_semaine")
    wk = ad.groupby(["iu_ac", "iso_annee", "iso_semaine"]).agg(kxh=("k_x_h", "sum"), n_h=("n_heures", "sum")).reset_index()
    wk = wk.join(wexp, on=["iso_annee", "iso_semaine"])
    wk["k_semaine"] = wk["kxh"] / wk["n_h"]
    wk["semaine_complete"] = (wk["n_h"] / wk["h_att_semaine"]) >= p.min_cov_week

    adc = ad[ad["complet"]].copy()
    adc["dow"] = adc["date"].dt.day_of_week
    adc["mois"] = adc["date"].dt.month
    adc = adc.merge(wk[["iu_ac", "iso_annee", "iso_semaine", "k_semaine", "semaine_complete"]],
                    on=["iu_ac", "iso_annee", "iso_semaine"], how="left")
    adc["coef"] = np.where(adc["semaine_complete"], adc["k"] / adc["k_semaine"], np.nan)

    # Statistiques par tronçon
    st = describe(ah, ["iu_ac"], "k").set_index("iu_ac")
    total_h = int(expected_hours(pd.Series(pd.date_range(ah["date"].min(), ah["date"].max(), freq="D"))).sum())
    st["couverture_heures"] = st["n_obs"] / total_h
    st["n_jours_complets"] = adc.groupby("iu_ac").size()
    st = arcs[["libelle", "sens"]].join(st)

    prof_abs = ah.groupby(["iu_ac", "dow", "hour"])["k"].mean().unstack(["dow", "hour"]).reindex(order)
    prof_norm = ah.groupby(["iu_ac", "dow", "hour"])["coef"].mean().unstack(["dow", "hour"]).reindex(order)
    dprof_abs = adc.groupby(["iu_ac", "dow"])["k"].mean().unstack("dow").reindex(order)
    dprof_norm = adc.groupby(["iu_ac", "dow"])["coef"].mean().unstack("dow").reindex(order)
    for nm, pr in (("profil_horaire_absolu_par_jour_semaine", prof_abs),
                   ("profil_horaire_normalise_par_jour_semaine", prof_norm)):
        out = pr.copy()
        out.columns = [f"{DOW_SHORT[d]}_{h:02d}" for d, h in out.columns]
        save_csv(out, sub, f"troncons_{nm}", index=True)
    save_csv(dprof_abs.rename(columns=DOW_NAMES), sub, "troncons_profil_journalier_absolu", index=True)
    save_csv(dprof_norm.rename(columns=DOW_NAMES), sub, "troncons_profil_journalier_normalise", index=True)

    sens = arcs["sens"]
    cmp = pd.concat([_compare_rows(prof_abs, sens, "horaire_absolu"),
                     _compare_rows(prof_norm, sens, "horaire_normalise"),
                     _compare_rows(dprof_abs, sens, "journalier_absolu"),
                     _compare_rows(dprof_norm, sens, "journalier_normalise")], axis=1)
    synth = st.join(cmp).reset_index()
    save_csv(synth, sub, "troncons_synthese")
    cols = [c for c in synth.columns if c.endswith("_corr_sens") or c.endswith("_rmse_sens")]
    dist = synth.groupby("sens")[cols].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T.reset_index()
    save_csv(dist, sub, "troncons_distribution_corr_rmse_vs_sens")
    rep("06 - DISTRIBUTION DES CORRELATIONS / RMSE TRONCON VS SENS", dist, 120)
    rep("06 - STATISTIQUES PAR TRONCON (extrait)", synth[["iu_ac", "libelle", "sens", "n_obs", "moyenne",
                                                        "ecart_type", "p05", "p50", "p95", "couverture_heures"]], 200)

    # Heatmaps
    hm = [
        ("troncon_x_heure", ah.groupby(["iu_ac", "hour"])["k"].mean().unstack(),
         ah.groupby(["iu_ac", "hour"])["coef"].mean().unstack(), "heure", None),
        ("troncon_x_jour_semaine", adc.groupby(["iu_ac", "dow"])["k"].mean().unstack(),
         adc.groupby(["iu_ac", "dow"])["coef"].mean().unstack(), "jour de semaine", DOW_SHORT),
    ]
    mabs = adc.groupby(["iu_ac", "mois"])["k"].mean().unstack()
    mnorm = mabs.div(adc.groupby("iu_ac")["k"].mean(), axis=0)
    hm.append(("troncon_x_mois", mabs, mnorm, "mois", None))
    for nm, a, n, xl, xt in hm:
        a, n = a.reindex(order), n.reindex(order)
        save_csv(a, sub, f"heatmap_{nm}_absolu", index=True)
        save_csv(n, sub, f"heatmap_{nm}_normalise", index=True)
        plot_heatmap(a, f"k moyen - {nm} (lignes : PE puis PI, triés par libellé)", sub, f"heatmap_{nm}_absolu",
                     xl, "k moyen (%)", ylabels=ylabels, xticklabels=xt)
        plot_heatmap(n, f"Coefficient normalisé - {nm}", sub, f"heatmap_{nm}_normalise", xl, "coefficient",
                     center=1.0, ylabels=ylabels, xticklabels=xt)

    # PI vs PE
    hs = pd.concat([Lx["hourly"].assign(sens=s) for s, Lx in Ls.items()], ignore_index=True)
    ds = pd.concat([Lx["daily"].assign(sens=s) for s, Lx in Ls.items()], ignore_index=True)
    ws = pd.concat([Lx["weekly"].assign(sens=s) for s, Lx in Ls.items()], ignore_index=True)
    for value, tag, r1 in (("k", "absolu", False), ("coef", "normalise", True)):
        st = describe(hs, ["sens", "hour"], value)
        save_csv(st, sub, f"PI_PE_horaire_{tag}")
        plot_profile(st, "hour", "sens", f"PI vs PE - profil horaire {tag}", sub, f"PI_PE_horaire_{tag}",
                     "k (%)" if value == "k" else "coefficient horaire", "heure (t_1h - 1 h)", r1, HOUR_TICKS)
        st = describe(ds, ["sens", "dow"], value)
        save_csv(st, sub, f"PI_PE_journalier_{tag}")
        plot_profile(st, "dow", "sens", f"PI vs PE - profil journalier {tag}", sub, f"PI_PE_journalier_{tag}",
                     "k (%)" if value == "k" else "coefficient journalier", "jour de semaine", r1, DOW_TICKS)
        st = describe(ws, ["sens", "iso_semaine"], value)
        save_csv(st, sub, f"PI_PE_hebdomadaire_{tag}")
        plot_profile(st, "iso_semaine", "sens", f"PI vs PE - profil hebdomadaire {tag}", sub,
                     f"PI_PE_hebdomadaire_{tag}", "k (%)" if value == "k" else "k_semaine / k_annee_iso",
                     "semaine ISO", r1, WEEK_TICKS)
    for dow in range(7):
        st = describe(hs[hs["dow"] == dow], ["sens", "hour"], "coef")
        save_csv(st, sub, f"PI_PE_horaire_normalise_{DOW_NAMES[dow]}")
        plot_profile(st, "hour", "sens", f"PI vs PE - profil horaire normalisé - {DOW_NAMES[dow]}", sub,
                     f"PI_PE_horaire_normalise_{DOW_NAMES[dow]}", "coefficient horaire", "heure (t_1h - 1 h)",
                     True, HOUR_TICKS)
    rows = []
    for lvl, df_, mod in (("horaire_jour_semaine", hs, ["dow", "hour"]), ("journalier", ds, ["dow"]),
                          ("hebdomadaire", ws, ["iso_semaine"])):
        for value in ("k", "coef"):
            pv = df_.groupby(["sens"] + mod)[value].mean().unstack(mod)
            if {"PI", "PE"} <= set(pv.index):
                rmse, corr, n = rmse_nan(pv.loc["PI"].values.astype(float), pv.loc["PE"].values.astype(float))
                rows.append({"niveau": lvl, "valeur": value, "corr_PI_PE": corr, "rmse_PI_PE": rmse, "n_points": n})
    t = pd.DataFrame(rows)
    save_csv(t, sub, "PI_PE_correlation_rmse_profils")
    rep("06 - PI VS PE : CORRELATION / RMSE DES PROFILS MOYENS", t)


# --------------------------------------------------------------------------- 07 stabilité
def year_matrices(df: pd.DataFrame, year_col: str, modal: list[str], value: str, name: str, title: str) -> None:
    """Profils moyens par année, matrices de corrélation et de RMSE entre années."""
    sub = "07"
    d = df[df[value].notna()]
    prof = d.groupby([year_col] + modal)[value].mean().unstack(modal)
    nobs = d.groupby(year_col)[value].size()
    years = list(prof.index)
    corr = pd.DataFrame(np.nan, index=years, columns=years)
    rmse = corr.copy()
    ncom = corr.copy()
    for a in years:
        for b in years:
            r, c, n = rmse_nan(prof.loc[a].values.astype(float), prof.loc[b].values.astype(float))
            corr.loc[a, b], rmse.loc[a, b], ncom.loc[a, b] = c, r, n
    for nm, m in (("correlation", corr), ("rmse", rmse), ("n_modalites_communes", ncom)):
        m.index.name = year_col
        save_csv(m, sub, f"{name}_{nm}_entre_annees", index=True)
    save_csv(nobs.rename("n_obs").reset_index(), sub, f"{name}_effectifs_par_annee")
    plot_matrix(corr, f"Corrélation entre années - {title}", sub, f"{name}_correlation_entre_annees")
    plot_matrix(rmse, f"RMSE entre années - {title}", sub, f"{name}_rmse_entre_annees", "{:.4f}")
    st = describe(d, modal, value)
    save_csv(st, sub, f"{name}_stats_par_modalite")
    save_csv(describe(d, [year_col] + modal, value), sub, f"{name}_stats_par_annee_et_modalite")
    rep(f"07 - {title} : CORRELATION ENTRE ANNEES", corr.reset_index())
    rep(f"07 - {title} : RMSE ENTRE ANNEES", rmse.reset_index())
    rep(f"07 - {title} : EFFECTIFS PAR ANNEE", nobs.rename("n_obs").reset_index())
    summ = st[["moyenne", "ecart_type", "cv", "iqr", "n_obs"]].describe().T.reset_index()
    rep(f"07 - {title} : DISTRIBUTION (sur les modalités) DES MOYENNES / ECARTS-TYPES / CV / IQR", summ)


def section_stability(L: dict) -> None:
    year_matrices(L["hourly"], "annee", ["dow", "hour"], "coef", "horaire_jour_semaine_x_heure",
                  "Profil horaire normalisé (jour de semaine x heure)")
    year_matrices(L["daily"], "annee", ["dow"], "coef", "journalier", "Profil journalier normalisé")
    year_matrices(L["weekly"], "iso_annee", ["iso_semaine"], "coef", "hebdomadaire",
                  "Profil hebdomadaire normalisé (année ISO)")
    year_matrices(L["monthly"], "annee", ["mois"], "coef", "mensuel", "Profil mensuel normalisé")
    h = L["hourly"]
    rows = []
    for dow in range(7):
        d = h[(h["dow"] == dow) & h["coef"].notna()]
        prof = d.groupby(["annee", "hour"])["coef"].mean().unstack("hour")
        ys = list(prof.index)
        for i, a in enumerate(ys):
            for b in ys[i + 1:]:
                r, c, n = rmse_nan(prof.loc[a].values.astype(float), prof.loc[b].values.astype(float))
                rows.append({"jour_semaine": DOW_NAMES[dow], "annee_a": a, "annee_b": b, "correlation": c,
                             "rmse": r, "n_heures_communes": n})
    t = pd.DataFrame(rows)
    save_csv(t, "07", "horaire_par_jour_semaine_paires_annees")
    rep("07 - PROFIL HORAIRE NORMALISE PAR JOUR DE SEMAINE : PAIRES D'ANNEES", t, 200)


# --------------------------------------------------------------------------- rapport
CONVENTIONS = """\
- Variable étudiée : taux d'occupation k (%). Aucune imputation ; k manquant exclu des calculs.
- Horodate de référence : ts = t_1h - 1 heure (début de l'heure mesurée), en heure locale Europe/Paris.
  Date civile, heure, jour de semaine, mois, année, semaine ISO dérivés de ts.
- Jointure calendrier : date civile de ts = colonne date du calendrier journalier.
- Périmètre : libellés commençant par PI_ ou PE_ ; arcs ouverts uniquement (etat_barre = 1).
- Doublons (iu_ac, t_1h) : comptés, non supprimés ; au sein d'un couple (tronçon, heure), les valeurs sont moyennées
  lors de la préagrégation tronçon-heure.
- Préagrégation 1 (tronçon-heure) : moyenne de k par (iu_ac, ts).
- Préagrégation 2 (réseau-heure) : moyenne spatiale NON pondérée des tronçons valides par heure.
  Couverture spatiale d'une heure = tronçons valides appartenant au dénominateur / taille du dénominateur.
  Dénominateur : panel fixe fourni (--spatial-panel) ou, à défaut, dénominateur THEORIQUE = tous les tronçons
  du périmètre (voir section DENOMINATEUR SPATIAL). Une heure est retenue si couverture spatiale >=
  --min-cov-spatial. Idem par sens (PI, PE) avec le dénominateur du sens. Aucune imputation.
- Couverture temporelle d'une période (jour, semaine ISO, mois, année ISO, année civile) = heures réseau retenues
  / heures attendues, calculée directement pour chaque période (pas de propagation de l'incomplétude des jours).
  Heures attendues : 23 le dernier dimanche de mars, 24 sinon (convention inchangée ; l'heure dupliquée
  d'octobre est fusionnée). Une période est valide si couverture temporelle >= seuil de sa maille
  (--min-cov-day / --min-cov-week / --min-cov-month / --min-cov-year). Seuils par défaut : src/periph/config.py
  (provisoires). Colonnes : n_heures_valides (disponibles), n_heures_attendues, couverture_temporelle,
  couverture_spatiale_moy.
- Occupation d'une période = moyenne des heures réseau retenues de la période.
  Les profils journaliers utilisent les jours valides.
- Coefficient horaire = k_heure / k_jour (jour valide), calculé pour chaque journée réelle.
- Coefficient journalier = k_jour / k_semaine_ISO (jour et semaine valides), pour chaque semaine réelle.
- Coefficient hebdomadaire = k_semaine / k_annee_ISO (semaine et année ISO valides).
- Coefficient mensuel = k_mois / k_annee_civile (mois et année civile valides).
- Coefficient journalier relatif à l'année (05_calendrier) = k_jour / k_annee_ISO (année ISO valide).
- Les dénominateurs sont calculés sur l'ensemble des données avant tout filtre de décomposition.
- Statistiques de dispersion calculées sur les observations préagrégées (réseau-heure, réseau-jour, semaine, mois),
  jamais sur les mesures brutes des tronçons. n_mesures_brutes = somme des mesures tronçon-heure sous-jacentes ;
  n_obs = nombre d'observations préagrégées ; couverture_moy = moyenne de la part de tronçons valides.
- Graphiques de profils : courbe moyenne ; bande P25-P75 si <= 7 courbes ; bande P10-P90 si <= 3 courbes ;
  ligne de référence à 1 pour les profils normalisés. Boxplots : moustaches P5-P95.
- Différences entre catégories : diff_abs = valeur - valeur_ref ; diff_rel = diff_abs / valeur_ref
  (moyenne et médiane), à clés identiques (jour de semaine, mois...). Aucune interprétation causale.
- Vacances : seule la colonne type_sem_vacances du calendrier est utilisée, valeurs conservées telles quelles
  (ordre : normale, pre_vacances, vacances_debut, vacances, vacances_fin, rentree). Aucune catégorie n'est
  reconstruite ni reclassée ; les catégories inattendues sont signalées et placées après l'ordre officiel ;
  une valeur manquante ou une date absente du calendrier est étiquetée 'inconnu'. Référence des différences :
  normale. Maille hebdomadaire : catégorie de la semaine ISO = catégorie unique de ses 7 jours au
  calendrier ; les semaines à catégories multiples sont listées et exclues des statistiques hebdo par catégorie.
  Aucune décomposition mensuelle par catégorie (catégorie définie à la semaine).
- Analyse spatiale : jour / semaine valides par tronçon selon les mêmes seuils de couverture temporelle ; profil du sens = moyenne non pondérée des
  profils des tronçons du sens ; corrélation de Pearson et RMSE sur les positions communes non manquantes.
  Heatmap tronçon x mois normalisée = k_mois_tronçon / k_moyen_tronçon (jours complets).
- Stabilité : profils moyens par année des coefficients ; corrélation de Pearson et RMSE entre années sur les
  modalités communes. Aucun seuil de stabilité n'est appliqué.
"""


def write_report(p, cal_info: dict, t_start: float) -> None:
    lines = ["RAPPORT GLOBAL - ANALYSE STATISTIQUE DU TAUX D'OCCUPATION DU PERIPHERIQUE",
             f"Généré le {time.strftime('%Y-%m-%d %H:%M:%S')} en {time.perf_counter() - t_start:.1f} s",
             "Document descriptif : aucune interprétation.", "",
             "PARAMETRES D'EXECUTION"]
    for k, v in vars(p).items():
        lines.append(f"  {k} = {v}")
    lines += ["", "CALENDRIER (colonnes détectées)"] + [f"  {k} = {v}" for k, v in cal_info.items()
                                                         if not k.startswith("_")]
    lines += ["", "CONVENTIONS DE CALCUL", CONVENTIONS]
    lines += REPORT
    lines += ["", "=" * 100, "FICHIERS PRODUITS", "=" * 100]
    for sd in SUBDIRS.values():
        files = sorted(str(f) for f in SAVED if f.parent.name == sd)
        lines.append(f"[{sd}] ({len(files)} fichiers)")
        lines += [f"  {f}" for f in files]
    path = OUT / "rapport_global.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Rapport : {path}")


# --------------------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", default="data/periph_2020_2025.parquet")
    ap.add_argument("--calendar", default="data/calendrier_jour.csv")
    ap.add_argument("--out", default="reports/analyse_statistique")
    ap.add_argument("--years", nargs="+", type=int, default=list(CFG.YEARS_ANALYSIS_DEFAULT))
    ap.add_argument("--min-cov-spatial", type=float, default=CFG.MIN_COVERAGE_SPATIAL,
                    help="Couverture spatiale minimale d'une heure réseau (tronçons valides / dénominateur).")
    ap.add_argument("--min-cov-day", type=float, default=CFG.MIN_COVERAGE_DAY,
                    help="Couverture temporelle minimale d'un jour (heures réseau valides / attendues).")
    ap.add_argument("--min-cov-week", type=float, default=CFG.MIN_COVERAGE_WEEK)
    ap.add_argument("--min-cov-month", type=float, default=CFG.MIN_COVERAGE_MONTH)
    ap.add_argument("--min-cov-year", type=float, default=CFG.MIN_COVERAGE_YEAR)
    ap.add_argument("--spatial-panel", default=CFG.SPATIAL_PANEL_FILE,
                    help="Fichier CSV (colonne iu_ac) du panel fixe de tronçons servant de dénominateur spatial. "
                         "Par défaut : dénominateur théorique = tous les tronçons du périmètre.")
    ap.add_argument("--cal-date-col", default=None)
    ap.add_argument("--cal-vac-col", default=None)
    ap.add_argument("--cal-ferie-col", default=None)
    return ap.parse_args()


def main() -> None:
    global OUT
    p = parse_args()
    p.years = sorted(set(p.years))
    reserved = sorted(set(p.years) & set(CFG.YEARS_BACKTEST_RESERVED))
    if reserved:
        sys.exit(f"Années réservées au backtest final, non analysables : {reserved} (DECISIONS.md D7)")
    if CFG.ENABLE_IMPUTATION:
        sys.exit("ENABLE_IMPUTATION=True non supporté : aucune imputation n'est autorisée (D9).")
    OUT = Path(p.out)
    for sd in SUBDIRS.values():
        (OUT / sd).mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    with step("Chargement des mesures (lecture unique)"):
        df, arcs, load = load_measures(Path(p.parquet), p.years)
        print(f"   {len(df):,} lignes, {len(arcs)} tronçons")
    with step("Chargement du calendrier"):
        cal, cal_info = load_calendar(Path(p.calendar), p.cal_date_col, p.cal_vac_col, p.cal_ferie_col)
        print(f"   colonnes : {cal_info['colonne_date']} / {cal_info['colonne_vacances']} / {cal_info['colonne_ferie']}")
    with step("00 - Qualité et couverture"):
        section_quality(df, arcs, load)
        section_calendar_quality(df["date"], cal, cal_info)
        traffic_dates = df["date"].unique()
    with step("Préagrégations tronçon-heure et réseau-heure"):
        obs = df.loc[df["k_valid"], ["iu_ac", "ts", "k"]]
        arc_hour = obs.groupby(["iu_ac", "ts"]).agg(k=("k", "mean"), n_meas=("k", "size")).reset_index()
        arc_hour["sens"] = arc_hour["iu_ac"].map(arcs["sens"])
        del obs, df
        if p.spatial_panel:
            pan = pd.read_csv(p.spatial_panel, encoding="utf-8-sig")
            panel = set(pan["iu_ac"].astype(str))
            denom = arcs[arcs.index.astype(str).isin(panel)]
            denom_label = (f"PANEL FIXE fourni ({p.spatial_panel}) : {len(denom)} tronçons du périmètre "
                           f"({len(panel)} identifiants dans le fichier)")
        else:
            denom = arcs
            denom_label = f"THEORIQUE (aucun panel fourni) : tous les tronçons du périmètre, {len(arcs)} tronçons"
        print(f"   Dénominateur spatial : {denom_label}")
        arc_hour["in_panel"] = arc_hour["iu_ac"].isin(denom.index)
        n_sens = denom["sens"].value_counts()
        hg = network_hourly(arc_hour, len(denom), p.min_cov_spatial)
        hs = network_hourly(arc_hour, n_sens, p.min_cov_spatial, by="sens")
    with step("Niveaux temporels et coefficients"):
        L = build_levels(hg[["ts", "k", "n_arcs", "n_arcs_denominateur", "n_arcs_attendus", "n_meas", "coverage"]],
                         cal, p)
        Ls = {s: build_levels(g.drop(columns="sens"), cal, p) for s, g in hs.groupby("sens")}
        section_completeness(L, p, denom_label)
        section_vacation_counts(cal, traffic_dates, L)
    with step("01 - Profils horaires"):
        section_hourly(L)
    with step("02 - Profils journaliers"):
        section_daily(L)
    with step("03 - Profils hebdomadaires"):
        section_weekly(L, Ls, p.years)
    with step("04 - Profils mensuels"):
        section_monthly(L)
    with step("05 - Influence du calendrier"):
        section_calendar(L, cal)
    with step("06 - Analyse spatiale"):
        section_spatial(arc_hour, arcs, Ls, p)
    with step("07 - Stabilité des profils"):
        section_stability(L)
    with step("Rapport global"):
        write_report(p, cal_info, t_start)
    print(f"Terminé en {time.perf_counter() - t_start:.1f} s - {len(SAVED)} fichiers dans {OUT}")


if __name__ == "__main__":
    main()
