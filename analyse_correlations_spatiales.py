#!/usr/bin/env python
"""Analyse descriptive des corrélations spatiales du taux d'occupation k entre tronçons du périphérique.

PI et PE sont traités séparément (aucune matrice ne mélange les deux sens). Ordre physique des tronçons
obtenu par chaînage nœud aval -> nœud amont dans arcs.csv (logique de check_periph.py).
Résultats : reports/analyse_correlations_spatiales/ (CSV, PNG, rapport_correlations.txt). Aucune interprétation.

Usage :
    python analyse_correlations_spatiales.py [--years 2022 2023 2024 2025] [--min-common-hours 500]
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from periph import config as CFG  # noqa: E402
from periph.analysis.spatial_correlation import pearson_columnwise  # noqa: E402
from periph.topology import build_ring, normalize_arcs  # noqa: E402

# Paires sans aucune année exploitable : avertissements numpy attendus (résultat NaN conservé).
warnings.filterwarnings("ignore", category=RuntimeWarning, message=".*(empty slice|Degrees of freedom|All-NaN).*")

SUBDIRS = {
    "00": "00_qualite",
    "01": "01_correlations_brutes",
    "02": "02_correlations_residuelles",
    "03": "03_distance_topologique",
    "04": "04_correlations_decalees",
    "05": "05_troncons_correles",
    "06": "06_stabilite_annuelle",
}
LAGS = [-3, -2, -1, 0, 1, 2, 3]
SENS = ("PI", "PE")
DPI = 150
TOP_N = 5
PAIR_CHUNK = 64

OUT = Path("reports/analyse_correlations_spatiales")
SAVED: list[Path] = []
REPORT: list[str] = []


# --------------------------------------------------------------------------- utilitaires
@contextmanager
def step(name: str):
    t0 = time.perf_counter()
    print(f"[{time.strftime('%H:%M:%S')}] >> {name}", flush=True)
    yield
    print(f"[{time.strftime('%H:%M:%S')}]    {name} terminé en {time.perf_counter() - t0:.1f} s", flush=True)


def save_csv(df: pd.DataFrame, sub: str, name: str, index: bool = False) -> None:
    path = OUT / SUBDIRS[sub] / f"{name}.csv"
    df.to_csv(path, index=index, encoding="utf-8-sig")  # BOM : lisible par Excel sous Windows
    SAVED.append(path)


def save_fig(fig, sub: str, name: str) -> None:
    path = OUT / SUBDIRS[sub] / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    SAVED.append(path)


def rep(title: str, obj=None, max_rows: int = 80) -> None:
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
        REPORT.extend(f"{k} : {v}" for k, v in obj.items())
    else:
        REPORT.append(str(obj))


def quantile_stats(s: pd.Series) -> dict:
    s = s.dropna()
    q = s.quantile([0.10, 0.25, 0.50, 0.75, 0.90]) if len(s) else pd.Series(np.nan, index=[0.1, 0.25, 0.5, 0.75, 0.9])
    return {"n_paires": len(s), "moyenne": s.mean(), "mediane": q[0.50], "ecart_type": s.std(),
            "p10": q[0.10], "p25": q[0.25], "p75": q[0.75], "p90": q[0.90]}


def grouped_stats(df: pd.DataFrame, by: list[str], cols: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        for c in cols:
            rows.append({**dict(zip(by, key)), "mesure": c, **quantile_stats(g[c])})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- chargement
def parse_times(s: pd.Series) -> tuple[pd.Series, pd.Series, str]:
    """Horodate absolue (UTC naïve si fuseau connu) et horodate locale Europe/Paris naïve."""
    t = s
    if not pd.api.types.is_datetime64_any_dtype(t):
        try:
            t = pd.to_datetime(t, errors="raise")
        except (ValueError, TypeError):
            t = pd.to_datetime(t, errors="coerce", utc=True)
    if isinstance(t.dtype, pd.DatetimeTZDtype):
        return (t.dt.tz_convert("UTC").dt.tz_localize(None),
                t.dt.tz_convert("Europe/Paris").dt.tz_localize(None), "avec_fuseau")
    return t, t, "sans_fuseau"


def load_data(path: Path, years: list[int]) -> tuple[pd.DataFrame, dict]:
    """Lecture unique du parquet ; arcs ouverts, k valide, PI/PE, années ; traitement des doublons."""
    names = pq.read_schema(path).names
    req = ["iu_ac", "libelle", "t_1h", "k", "etat_barre"]
    miss = [c for c in req if c not in names]
    if miss:
        sys.exit(f"Colonnes absentes du parquet : {miss}")
    raw = pd.read_parquet(path, columns=req)
    info: dict = {"lignes_fichier": len(raw)}
    lib = raw["libelle"].astype(str)
    raw = raw[lib.str.startswith(("PI_", "PE_")).values]
    info["lignes_PI_PE"] = len(raw)
    t_abs, t_loc, mode = parse_times(raw["t_1h"])
    info["mode_horodate"] = mode
    ts_abs = t_abs - pd.Timedelta(hours=1)
    ts_loc = t_loc - pd.Timedelta(hours=1)
    keep = ts_loc.dt.year.isin(years).values
    raw, ts_abs, ts_loc = raw[keep], ts_abs[keep], ts_loc[keep]
    info["lignes_annees_selectionnees"] = len(raw)
    eb = pd.to_numeric(raw["etat_barre"], errors="coerce")
    is_open = eb.eq(1).values if eb.notna().any() else \
        raw["etat_barre"].astype(str).str.strip().str.lower().isin({"1", "ouvert", "open", "true"}).values
    k = pd.to_numeric(raw["k"], errors="coerce").values
    ok = is_open & ~np.isnan(k)
    info["lignes_arcs_ouverts"] = int(is_open.sum())
    info["lignes_ouvertes_k_valide"] = int(ok.sum())
    libv = raw["libelle"].astype(str).values
    df = pd.DataFrame({
        "iu_ac": raw["iu_ac"].astype(str).str.strip().values[ok],
        "libelle": libv[ok],
        "sens": np.where(pd.Series(libv[ok]).str.startswith("PI_").values, "PI", "PE"),
        "ts": ts_abs.values[ok],
        "ts_loc": ts_loc.values[ok],
        "k": k[ok].astype("float64"),
    })
    g = df.groupby(["iu_ac", "ts"])["k"].agg(["size", "nunique"])
    dup = g[g["size"] > 1]
    ident, contra = dup[dup["nunique"] == 1], dup[dup["nunique"] > 1]
    info["cles_iu_ac_t1h_dupliquees"] = len(dup)
    info["cles_doublons_identiques"] = len(ident)
    info["lignes_excedentaires_identiques_retirees"] = int((ident["size"] - 1).sum())
    info["cles_contradictoires_exclues"] = len(contra)
    info["lignes_contradictoires_exclues"] = int(contra["size"].sum())
    if len(contra):
        mask = pd.MultiIndex.from_frame(df[["iu_ac", "ts"]]).isin(contra.index)
        df = df[~mask]
    df = df.drop_duplicates(["iu_ac", "ts"]).reset_index(drop=True)
    info["observations_retenues"] = len(df)
    return df, info


# --------------------------------------------------------------------------- topologie
def physical_order(arcs: pd.DataFrame, sens: str) -> tuple[list[str], bool, pd.DataFrame, pd.DataFrame]:
    """Chaînage nœud aval -> nœud amont : délégué à periph.topology (logique unique du projet)."""
    ring = build_ring(normalize_arcs(arcs), sens, f"{sens}_")
    tab = ring.table.rename(columns={"direction": "sens"}).astype({"iu_ac": str})
    issues = ring.issues.rename(columns={"object": "objet"})
    return [str(i) for i in ring.order], ring.closed, tab, issues


# --------------------------------------------------------------------------- calculs
def wide(df: pd.DataFrame, value: str, cols: list[str]) -> pd.DataFrame:
    """Matrice horodate absolue x tronçon sur une grille horaire régulière (NaN = absent)."""
    w = df.pivot(index="ts", columns="iu_ac", values=value).reindex(columns=cols)
    grid = pd.date_range(w.index.min(), w.index.max(), freq="h")
    return w.reindex(grid)


def common_counts(w: pd.DataFrame) -> pd.DataFrame:
    m = w.notna().to_numpy(dtype=np.float32)
    return pd.DataFrame((m.T @ m).astype(np.int64), index=w.columns, columns=w.columns)


def colcorr(a: np.ndarray, b: np.ndarray, min_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Pearson colonne à colonne sur les lignes communes non manquantes (periph.analysis)."""
    return pearson_columnwise(a, b, min_n)


def plot_matrix(mat: pd.DataFrame, labels: list[str], title: str, sub: str, name: str,
                vmin: float = -1, vmax: float = 1, cmap: str = "RdBu_r", cbar: str = "corrélation") -> None:
    n = mat.shape[0]
    fig, ax = plt.subplots(figsize=(max(8, 0.13 * n + 3), max(7, 0.13 * n + 2)))
    im = ax.imshow(mat.to_numpy(dtype=float), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    fs = 4 if n > 40 else 7
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=90, fontsize=fs)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=fs)
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03, label=cbar)
    save_fig(fig, sub, name)


def matrices_for(w: pd.DataFrame, min_n: int) -> dict:
    return {"pearson": w.corr(method="pearson", min_periods=min_n),
            "spearman": w.corr(method="spearman", min_periods=min_n),
            "n_heures_communes": common_counts(w)}


def pair_table(cols: list[str], pos: dict, n_loop: int, mats: dict, sens: str) -> pd.DataFrame:
    """Toutes les paires ordonnées (i != j) du même sens, distances et corrélations."""
    nc = len(cols)
    ii, jj = np.meshgrid(np.arange(nc), np.arange(nc), indexing="ij")
    sel = ii != jj
    ii, jj = ii[sel], jj[sel]
    p = np.array([pos.get(c, np.nan) for c in cols], dtype=float)
    d_or = np.mod(p[jj] - p[ii], n_loop) if n_loop else np.full(len(ii), np.nan)
    t = pd.DataFrame({"sens": sens, "iu_ac_i": np.array(cols)[ii], "iu_ac_j": np.array(cols)[jj],
                      "distance_orientee": d_or, "distance_min": np.minimum(d_or, n_loop - d_or)})
    for key, m in mats.items():
        t[key] = m.to_numpy(dtype=float)[ii, jj]
    return t


def lagged(wb: pd.DataFrame, wr: pd.DataFrame, pairs: pd.DataFrame, min_n: int) -> pd.DataFrame:
    """Corrélations décalées k_i(t) vs k_j(t + lag) sur la grille horaire régulière (horodates réelles)."""
    idx = {c: i for i, c in enumerate(wb.columns)}
    ia = pairs["iu_ac_i"].map(idx).to_numpy()
    ja = pairs["iu_ac_j"].map(idx).to_numpy()
    out = []
    for name, w in (("brut", wb.to_numpy(dtype=float)), ("residuel", wr.to_numpy(dtype=float))):
        for lag in LAGS:
            shifted = np.full_like(w, np.nan)
            if lag > 0:
                shifted[:-lag] = w[lag:]
            elif lag < 0:
                shifted[-lag:] = w[:lag]
            else:
                shifted = w
            r_all, n_all = np.empty(len(ia)), np.empty(len(ia))
            for s in range(0, len(ia), PAIR_CHUNK):
                sl = slice(s, s + PAIR_CHUNK)
                r_all[sl], n_all[sl] = colcorr(w[:, ia[sl]], shifted[:, ja[sl]], min_n)
            out.append(pd.DataFrame({"type": name, "lag_h": lag, "iu_ac_i": pairs["iu_ac_i"].values,
                                     "iu_ac_j": pairs["iu_ac_j"].values,
                                     "distance_signee": pairs["distance_signee"].values,
                                     "correlation": r_all, "n_heures_communes": n_all.astype(int)}))
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- main
CONVENTIONS = """\
- Variable : taux d'occupation k. Observations retenues : arcs ouverts (etat_barre = 1), k valide, PI_/PE_.
  Aucune imputation, aucun remplacement par 0.
- Horodate : ts = t_1h - 1 h. Si t_1h porte un fuseau, les calculs temporels (grille, décalages) utilisent
  l'horodate absolue UTC et les profils (jour de semaine, heure) l'heure locale Europe/Paris ; sinon l'horodate
  fournie est utilisée telle quelle pour les deux. Année d'une observation = année locale.
- Doublons (iu_ac, t_1h) : clés à valeurs k identiques réduites à une observation ; clés à valeurs k
  contradictoires exclues de l'analyse (comptées en 00_qualite). Données sources non modifiées.
- Ordre physique : chaînage nœud aval -> nœud amont (arcs.csv), départ = tronçon de plus petit libellé ;
  position 0..n-1 dans le sens de circulation. Tronçons absents de la chaîne : sans distance.
- Corrélations : Pearson et Spearman par paire sur les heures simultanément disponibles ; NaN si heures
  communes < --min-common-hours. PI et PE traités séparément.
- Résidu = k observé - moyenne de k du même tronçon pour le même (jour de semaine, heure locale), moyenne
  calculée sur toutes les années sélectionnées. Analyse descriptive, pas une évaluation hors échantillon.
- Distance orientée d(i, j) = (pos_j - pos_i) mod n : nombre de tronçons parcourus de i vers j dans le sens de
  circulation. Distance minimale = min(d, n - d). Statistiques par distance minimale sur paires non ordonnées.
- Décalages : corrélation entre k_i(t) et k_j(t + lag), lag en heures, sur une grille horaire régulière
  (décalage des horodates réelles ; une heure absente reste absente). lag > 0 : j est observé APRES i.
  distance_signee = +d si j est d tronçons EN AVAL de i (d <= --lag-max-distance), -d si j est d tronçons EN AMONT.
- Stabilité annuelle : matrices de Pearson recalculées par année locale (résidus calculés avec le profil global).
"""


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet", default="data/periph_2020_2025.parquet")
    ap.add_argument("--arcs", default="arcs.csv")
    ap.add_argument("--out", default="reports/analyse_correlations_spatiales")
    ap.add_argument("--years", nargs="+", type=int, default=list(CFG.YEARS_ANALYSIS_DEFAULT))
    ap.add_argument("--min-common-hours", type=int, default=CFG.MIN_COMMON_HOURS)
    ap.add_argument("--lag-max-distance", type=int, default=3,
                    help="Distance orientée maximale (en tronçons) des paires voisines pour les décalages.")
    return ap.parse_args()


def main() -> None:
    global OUT
    p = parse_args()
    p.years = sorted(set(p.years))
    reserved = sorted(set(p.years) & set(CFG.YEARS_BACKTEST_RESERVED))
    if reserved:
        sys.exit(f"Années réservées au backtest final, non analysables : {reserved} (DECISIONS.md D7)")
    OUT = Path(p.out)
    for sd in SUBDIRS.values():
        (OUT / sd).mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    min_n = p.min_common_hours

    with step("Chargement (lecture unique du parquet)"):
        df, info = load_data(Path(p.parquet), p.years)
        print(f"   {len(df):,} observations retenues ; doublons contradictoires exclus : "
              f"{info['cles_contradictoires_exclues']:,} clés")
        save_csv(pd.DataFrame(list(info.items()), columns=["indicateur", "valeur"]), "00", "effectifs_et_doublons")
        rep("00 - EFFECTIFS ET DOUBLONS", info)

    with step("Topologie (arcs.csv)"):
        arcs = pd.read_csv(p.arcs, dtype=str, encoding="utf-8-sig")
        arcs["iu_ac"] = arcs["iu_ac"].str.strip()
        topo = {}
        for s in SENS:
            order, closed, tab, issues = physical_order(arcs, s)
            topo[s] = (order, closed)
            save_csv(tab, "00", f"ordre_physique_{s}")
            save_csv(issues, "00", f"ambiguites_topologiques_{s}")
            msg = f"{s} : {len(order)} tronçons chaînés, boucle fermée = {closed}, ambiguïtés = {len(issues)}"
            print("   " + msg)
            for r in issues.itertuples():
                print(f"     ! {r.type} : {r.objet} {r.detail}")
            rep(f"00 - TOPOLOGIE {s}", msg)
            if len(issues):
                rep(f"00 - AMBIGUITES TOPOLOGIQUES {s}", issues)

    with step("Résidus (profil tronçon x jour de semaine x heure)"):
        df["dow"] = df["ts_loc"].dt.day_of_week
        df["hour"] = df["ts_loc"].dt.hour
        df["annee"] = df["ts_loc"].dt.year
        df["k_profil"] = df.groupby(["iu_ac", "dow", "hour"])["k"].transform("mean")
        df["residu"] = df["k"] - df["k_profil"]
        prof = df.groupby(["sens", "iu_ac", "dow", "hour"])["k"].agg(["mean", "size"]).reset_index()
        save_csv(prof.rename(columns={"mean": "k_moyen", "size": "n_obs"}), "02", "profils_troncon_jour_heure")

    libelle = df.groupby("iu_ac")["libelle"].first()
    all_pairs, all_lags = [], []
    for s in SENS:
        order, closed = topo[s]
        d = df[df["sens"] == s]
        present = sorted(d["iu_ac"].unique())
        cols = [a for a in order if a in set(present)] + [a for a in present if a not in set(order)]
        outside = [a for a in present if a not in set(order)]
        cov = d.groupby("iu_ac").size().reindex(cols).rename("n_heures").reset_index()
        cov["dans_chaine"] = cov["iu_ac"].isin(order)
        save_csv(cov, "00", f"heures_disponibles_par_troncon_{s}")
        if outside:
            rep(f"00 - TRONCONS {s} PRESENTS DANS LES DONNEES MAIS HORS CHAINE (sans distance)", ", ".join(outside))
        labels = [f"{libelle.get(a, a)}"[:30] for a in cols]
        pos = {a: i for i, a in enumerate(order)}

        with step(f"{s} - matrices brutes et résiduelles"):
            wb, wr = wide(d, "k", cols), wide(d, "residu", cols)
            mats = {}
            for kind, w, sub in (("brut", wb, "01"), ("residuel", wr, "02")):
                m = matrices_for(w, min_n)
                for name, mat in m.items():
                    save_csv(mat, sub, f"{s}_{name}_{kind}", index=True)
                    mats[f"{name}_{kind}"] = mat
                for name in ("pearson", "spearman"):
                    plot_matrix(m[name], labels, f"{s} - {name} {kind} (ordre physique)", sub, f"{s}_{name}_{kind}")
                nh = m["n_heures_communes"]
                plot_matrix(nh, labels, f"{s} - heures communes par paire", sub, f"{s}_n_heures_communes_{kind}",
                            vmin=0, vmax=float(nh.to_numpy().max()), cmap="viridis", cbar="heures")
                off = ~np.eye(len(cols), dtype=bool)
                n_below = int((nh.to_numpy()[off] < min_n).sum() // 2)
                rep(f"01/02 - {s} {kind} : paires sous le seuil de {min_n} heures communes", n_below)

        with step(f"{s} - distance topologique"):
            pt = pair_table(cols, pos, len(order),
                            {"pearson_brut": mats["pearson_brut"], "spearman_brut": mats["spearman_brut"],
                             "pearson_residuel": mats["pearson_residuel"],
                             "spearman_residuel": mats["spearman_residuel"],
                             "n_heures_communes": mats["n_heures_communes_brut"],
                             "n_heures_communes_residuel": mats["n_heures_communes_residuel"]}, s)
            pt["libelle_i"] = pt["iu_ac_i"].map(libelle)
            pt["libelle_j"] = pt["iu_ac_j"].map(libelle)
            all_pairs.append(pt)
            save_csv(pt, "03", f"{s}_paires_distance_correlations")
            metrics = ["pearson_brut", "pearson_residuel", "spearman_brut", "spearman_residuel"]
            unordered = pt[pt["iu_ac_i"] < pt["iu_ac_j"]]
            st_min = grouped_stats(unordered.dropna(subset=["distance_min"]), ["distance_min"], metrics)
            st_or = grouped_stats(pt.dropna(subset=["distance_orientee"]), ["distance_orientee"], metrics)
            save_csv(st_min, "03", f"{s}_stats_par_distance_min")
            save_csv(st_or, "03", f"{s}_stats_par_distance_orientee")
            rep(f"03 - {s} : CORRELATIONS PAR DISTANCE MINIMALE", st_min, 200)
            for xcol, st, tag in (("distance_min", st_min, "distance_min"),
                                  ("distance_orientee", st_or, "distance_orientee")):
                fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
                for ax, meth in zip(axes, ("pearson", "spearman")):
                    for kind, c in (("brut", "tab:blue"), ("residuel", "tab:orange")):
                        g = st[st["mesure"] == f"{meth}_{kind}"].sort_values(xcol)
                        ax.plot(g[xcol], g["moyenne"], color=c, lw=1.5, label=f"{kind} (moyenne)")
                        ax.fill_between(g[xcol], g["p25"], g["p75"], color=c, alpha=0.25, lw=0, label=f"{kind} P25-P75")
                        ax.fill_between(g[xcol], g["p10"], g["p90"], color=c, alpha=0.10, lw=0, label=f"{kind} P10-P90")
                    ax.set_title(f"{s} - {meth} selon {tag}")
                    ax.set_xlabel(f"{tag} (tronçons)")
                    ax.grid(alpha=0.3)
                    ax.axhline(0, color="black", lw=0.7)
                axes[0].set_ylabel("corrélation")
                axes[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
                save_fig(fig, "03", f"{s}_correlation_selon_{tag}")
            fig, ax = plt.subplots(figsize=(10, 5))
            for kind, c in (("brut", "tab:blue"), ("residuel", "tab:orange")):
                ax.scatter(unordered["distance_min"], unordered[f"pearson_{kind}"], s=4, alpha=0.3, color=c, label=kind)
            ax.set_xlabel("distance minimale (tronçons)")
            ax.set_ylabel("Pearson")
            ax.set_title(f"{s} - Pearson par paire selon la distance minimale")
            ax.grid(alpha=0.3)
            ax.legend()
            save_fig(fig, "03", f"{s}_nuage_pearson_distance_min")

        with step(f"{s} - corrélations décalées"):
            D, n_loop = p.lag_max_distance, len(order)
            nb = pt.dropna(subset=["distance_orientee"]).copy()
            nb["distance_signee"] = np.where(nb["distance_orientee"] <= D, nb["distance_orientee"],
                                             np.where(nb["distance_orientee"] >= n_loop - D,
                                                      -(n_loop - nb["distance_orientee"]), np.nan))
            nb = nb.dropna(subset=["distance_signee"])
            nb["distance_signee"] = nb["distance_signee"].astype(int)
            lg = lagged(wb, wr, nb[["iu_ac_i", "iu_ac_j", "distance_signee"]], min_n)
            lg.insert(0, "sens", s)
            all_lags.append(lg)
            save_csv(lg, "04", f"{s}_correlations_decalees_par_paire")
            agg = grouped_stats(lg, ["type", "distance_signee", "lag_h"], ["correlation"])
            save_csv(agg, "04", f"{s}_correlations_decalees_par_distance_et_lag")
            rep(f"04 - {s} : CORRELATIONS DECALEES (moyenne par distance signée et lag)",
                agg.pivot_table(index=["type", "distance_signee"], columns="lag_h", values="moyenne").reset_index(), 100)
            for kind in ("brut", "residuel"):
                g = agg[agg["type"] == kind]
                fig, ax = plt.subplots(figsize=(11, 5.5))
                dists = sorted(g["distance_signee"].unique())
                cmap = plt.get_cmap("coolwarm", max(len(dists), 2))
                for i, dist in enumerate(dists):
                    gg = g[g["distance_signee"] == dist].sort_values("lag_h")
                    ax.plot(gg["lag_h"], gg["moyenne"], marker="o", ms=3, color=cmap(i),
                            label=f"d={dist:+d} (n={int(gg['n_paires'].max())})")
                ax.set_xlabel("lag (h) : corrélation k_i(t) / k_j(t + lag)")
                ax.set_ylabel("corrélation de Pearson moyenne")
                ax.set_title(f"{s} - corrélations décalées {kind} par distance signée (d>0 : j en aval de i)")
                ax.grid(alpha=0.3)
                ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
                save_fig(fig, "04", f"{s}_correlations_decalees_{kind}")
                hm = g.pivot(index="distance_signee", columns="lag_h", values="moyenne")
                fig, ax = plt.subplots(figsize=(8, 0.4 * len(hm) + 2))
                im = ax.imshow(hm.to_numpy(dtype=float), cmap="viridis", aspect="auto")
                ax.set_xticks(range(hm.shape[1]))
                ax.set_xticklabels(hm.columns)
                ax.set_yticks(range(hm.shape[0]))
                ax.set_yticklabels(hm.index)
                ax.set_xlabel("lag (h)")
                ax.set_ylabel("distance signée")
                ax.set_title(f"{s} - Pearson moyen décalé {kind}")
                fig.colorbar(im, ax=ax)
                save_fig(fig, "04", f"{s}_heatmap_distance_lag_{kind}")

        with step(f"{s} - tronçons les plus corrélés"):
            keep_cols = ["iu_ac_i", "libelle_i", "iu_ac_j", "libelle_j", "distance_min", "distance_orientee",
                         "pearson_brut", "pearson_residuel", "spearman_brut", "spearman_residuel", "n_heures_communes"]
            for crit in ("pearson_residuel", "pearson_brut"):
                top = (pt.sort_values(["iu_ac_i", crit], ascending=[True, False], na_position="last")
                       .groupby("iu_ac_i", sort=False).head(TOP_N)[keep_cols].copy())
                top.insert(2, "rang", top.groupby("iu_ac_i").cumcount() + 1)
                top["iu_ac_i"] = pd.Categorical(top["iu_ac_i"], categories=cols, ordered=True)
                top = top.sort_values(["iu_ac_i", "rang"])
                save_csv(top, "05", f"{s}_top{TOP_N}_selon_{crit}")

        with step(f"{s} - stabilité annuelle"):
            year_of = d.drop_duplicates("ts").set_index("ts")["annee"]
            yr_idx = year_of.reindex(wb.index)
            rows, per_year = [], {}
            iu = np.triu_indices(len(cols), k=1)
            for kind, w in (("brut", wb), ("residuel", wr)):
                vecs = {}
                for y in p.years:
                    wy = w[(yr_idx == y).values]
                    if wy.notna().sum().sum() == 0:
                        continue
                    m = wy.corr(method="pearson", min_periods=min_n)
                    save_csv(m, "06", f"{s}_pearson_{kind}_{y}", index=True)
                    vecs[y] = m.to_numpy(dtype=float)[iu]
                    per_year.setdefault(kind, {})[y] = vecs[y]
                    rows.append({"sens": s, "type": kind, "annee": y, **quantile_stats(pd.Series(vecs[y]))})
                if not vecs:
                    continue
                arr = np.vstack(list(vecs.values()))
                pairs_stats = pd.DataFrame({
                    "iu_ac_i": np.array(cols)[iu[0]], "iu_ac_j": np.array(cols)[iu[1]],
                    "n_annees": (~np.isnan(arr)).sum(0), "moyenne": np.nanmean(arr, 0),
                    "ecart_type": np.nanstd(arr, 0, ddof=1) if arr.shape[0] > 1 else np.nan,
                    "minimum": np.nanmin(arr, 0), "maximum": np.nanmax(arr, 0)})
                pairs_stats["etendue"] = pairs_stats["maximum"] - pairs_stats["minimum"]
                save_csv(pairs_stats, "06", f"{s}_stabilite_par_paire_pearson_{kind}")
                rep(f"06 - {s} {kind} : DISTRIBUTION DES ECARTS-TYPES INTER-ANNUELS PAR PAIRE",
                    pd.DataFrame([quantile_stats(pairs_stats["ecart_type"])]))
                ys = list(vecs)
                cm = pd.DataFrame(np.nan, index=ys, columns=ys)
                md = cm.copy()
                for a in ys:
                    for b in ys:
                        ok = ~np.isnan(vecs[a]) & ~np.isnan(vecs[b])
                        if ok.sum() > 2:
                            cm.loc[a, b] = np.corrcoef(vecs[a][ok], vecs[b][ok])[0, 1]
                            md.loc[a, b] = np.mean(np.abs(vecs[a][ok] - vecs[b][ok]))
                save_csv(cm.rename_axis("annee"), "06", f"{s}_correlation_entre_annees_des_matrices_{kind}", index=True)
                save_csv(md.rename_axis("annee"), "06", f"{s}_ecart_absolu_moyen_entre_annees_{kind}", index=True)
                rep(f"06 - {s} {kind} : CORRELATION ENTRE ANNEES DES COEFFICIENTS PAR PAIRE", cm.reset_index())
                rep(f"06 - {s} {kind} : ECART ABSOLU MOYEN ENTRE ANNEES", md.reset_index())
                fig, ax = plt.subplots(figsize=(9, 5))
                data = [v[~np.isnan(v)] for v in vecs.values()]
                ax.boxplot(data, whis=(5, 95), showfliers=False)
                ax.set_xticks(range(1, len(ys) + 1))
                ax.set_xticklabels([f"{y}\n(n={len(v)})" for y, v in zip(ys, data)])
                ax.set_ylabel("Pearson par paire")
                ax.set_title(f"{s} - Pearson {kind} par année (boîte P25-P75, moustaches P5-P95)")
                ax.grid(alpha=0.3, axis="y")
                save_fig(fig, "06", f"{s}_pearson_{kind}_par_annee_boxplot")
            yt = pd.DataFrame(rows)
            save_csv(yt, "06", f"{s}_stats_pearson_par_annee")
            rep(f"06 - {s} : STATISTIQUES DES CORRELATIONS PAR ANNEE", yt)

    with step("Rapport"):
        lines = ["RAPPORT - ANALYSE DES CORRELATIONS SPATIALES DU TAUX D'OCCUPATION (PI et PE séparés)",
                 f"Généré le {time.strftime('%Y-%m-%d %H:%M:%S')} en {time.perf_counter() - t0:.1f} s",
                 "Document descriptif : aucune interprétation.", "", "PARAMETRES"]
        lines += [f"  {k} = {v}" for k, v in vars(p).items()]
        lines += [f"  MIN_COMMON_HOURS (config, provisoire) = {CFG.MIN_COMMON_HOURS}", "", "CONVENTIONS", CONVENTIONS]
        lines += REPORT
        lines += ["", "=" * 100, "FICHIERS PRODUITS", "=" * 100]
        for sd in SUBDIRS.values():
            files = sorted(str(f) for f in SAVED if f.parent.name == sd)
            lines.append(f"[{sd}] ({len(files)} fichiers)")
            lines += [f"  {f}" for f in files]
        path = OUT / "rapport_correlations.txt"
        path.write_text("\n".join(lines), encoding="utf-8-sig")
        print(f"Rapport : {path}")
    print(f"Terminé en {time.perf_counter() - t0:.1f} s - {len(SAVED)} fichiers dans {OUT}")


if __name__ == "__main__":
    main()
