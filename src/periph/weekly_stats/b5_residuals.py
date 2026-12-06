"""Bloc 5 — Résidus et prévisibilité des prévisions initiales annuelles (stratégie A).

Trois familles d'erreurs, jamais mélangées :
1. hors échantillon de l'exécution de référence : prévisions A enregistrées (années de validation), comparées au
   réel observé apparié (`pred = niveau x facteur`, `pair_ok`, critère D22) — cache `analysis/cache/weekly/
   targets.parquet` de l'analyse d'exécution ; à défaut, lecture des prévisions et comparaison non appariée ;
2. hors échantillon exploratoire : mêmes méthodes réestimées (`make_model`, même configuration) sur l'historique
   antérieur à l'émission initiale des années `residuals.refit_years`, comparées au niveau hebdomadaire de la
   série principale (sans désagrégation ni facteur d'appariement) ;
3. descriptives (dans l'échantillon) : mêmes méthodes ajustées sur toute la période, résidus d'ajustement.
Erreur = prévision - réel (points de taux d'occupation k) : positive = surestimation.
Aucune méthode n'est choisie : les comparaisons sont faites sur des populations identiques.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.weekly_stats import tools as T
from periph.weekly_stats import viz as V
from periph.weekly_stats.data import topological_distance

METHOD_COLORS = ["#1f5fbf", "#e8731a", "#1a9e5c", "#c92a2a", "#6741d9", "#8f5a00", "#0b7285"]
CTX = ["season", "is_vacation_week", "vacation_type", "has_holiday_weekday", "has_holiday_weekend", "has_bridge",
       "has_school_bridge", "holiday_position", "ordinary"]


def methods_of(panel) -> tuple[list[str], str]:
    r = panel.cfg.residuals
    ms = list(r.methods) if r.methods else list(panel.a_methods)
    ref = r.reference_method or panel.a_reference or (ms[0] if ms else "")
    if ref not in ms and ms:
        ref = ms[0]
    return ms, ref


def method_color(methods: list[str], m: str) -> str:
    return METHOD_COLORS[methods.index(m) % len(METHOD_COLORS)] if m in methods else "#555555"


# =========================================================================== chargement des erreurs A
def load_run_errors(panel) -> tuple[pd.DataFrame, str]:
    """Erreurs A hors échantillon de l'exécution (format long : une ligne par cible et par méthode)."""
    cfg = panel.cfg
    methods, _ = methods_of(panel)
    p = cfg.run_dir / "analysis" / "cache" / "weekly" / "targets.parquet"
    if p.is_file():
        t = pd.read_parquet(p)
        t["unit_id"] = t["unit_id"].astype(str)
        t["target_start"] = pd.to_datetime(t["target_start"])
        src = f"{p.relative_to(cfg.run_dir).as_posix()} (prévision appariée aux cellules observées, critère pair_ok)"
        t = t[t["pair_ok"].fillna(False).astype(bool)]
    else:
        from periph.run_analysis.evaluation import read_forecasts
        frames = []
        for ap in panel.approaches():
            a = read_forecasts(cfg.run_dir, "A", ap, ["method", "unit_id", "target_start", "value"])
            if a.empty:
                continue
            a["target_start"] = pd.to_datetime(a["target_start"])
            a = a.drop_duplicates(["method", "unit_id", "target_start"])
            pv = a.pivot_table(index=["unit_id", "target_start"], columns="method", values="value").add_prefix("predA_")
            frames.append(pv.reset_index().assign(approach=ap))
        if not frames:
            raise RuntimeError("ni cache d'évaluation (analysis/cache/weekly/targets.parquet) ni prévisions A lisibles")
        t = pd.concat(frames, ignore_index=True)
        f = panel.frame[["approach", "unit_id", "direction", "week_start", "iso_year", "iso_week", "observed_strict",
                         "raw_coverage", "reconstructed_cell_share"]].rename(columns={
            "week_start": "target_start", "iso_year": "target_iso_year", "iso_week": "target_iso_week",
            "observed_strict": "actual", "raw_coverage": "coverage"})
        t = t.merge(f, on=["approach", "unit_id", "target_start"], how="inner")
        t = t[np.isfinite(t["actual"])]
        src = ("prévisions A de l'exécution comparées au k observé (couverture >= "
               f"{cfg.data.observed_min_coverage:g}) sans facteur d'appariement : comparaison NON appariée")
    t = t[t["target_iso_year"].isin(cfg.years) & (t["target_start"] + pd.Timedelta(days=6) <= pd.Timestamp(cfg.max_date))]
    present = [m for m in methods if f"predA_{m}" in t]
    if not present:
        raise RuntimeError("aucune prévision A des méthodes demandées dans les cibles")
    common = np.isfinite(t[[f"predA_{m}" for m in present]].to_numpy("float64")).all(axis=1)
    t = t[common].copy()                          # population identique pour toutes les méthodes
    return _long(t, present, panel), src


def _long(t: pd.DataFrame, methods: list[str], panel) -> pd.DataFrame:
    keep = [c for c in ["approach", "unit_id", "direction", "target_iso_year", "target_iso_week", "target_start", "actual",
                        "coverage", "factor", "month", "vacation_week_category", "n_holidays", "n_bridge_days",
                        "n_vacation_days", "congestion_class", "reconstructed_cell_share", "policy_status"] if c in t]
    out = pd.concat([t[keep].assign(method=m, pred=t[f"predA_{m}"].to_numpy()) for m in methods], ignore_index=True)
    out = out.rename(columns={"target_iso_year": "iso_year", "target_iso_week": "iso_week", "target_start": "week_start"})
    return _context(out, panel)


def _context(e: pd.DataFrame, panel) -> pd.DataFrame:
    e["err"] = e["pred"] - e["actual"]
    e["abs_err"] = e["err"].abs()
    e["rel_err"] = e["err"] / e["actual"].where(e["actual"] > 0)
    wk = panel.weeks[["week_start"] + [c for c in CTX + ["month", "vacation_week_category", "n_vacation_days"]
                                       if c in panel.weeks and c not in e.columns]]
    e = e.merge(wk, on="week_start", how="left")
    if "direction" not in e or e["direction"].isna().any():
        dirs = panel.frame.drop_duplicates(["approach", "unit_id"])[["approach", "unit_id", "direction"]]
        e = e.drop(columns=[c for c in ["direction"] if c in e]).merge(dirs, on=["approach", "unit_id"], how="left")
    cfg = panel.cfg
    if "coverage" in e:
        e["classe_couverture"] = pd.cut(e["coverage"], cfg.residuals.coverage_bins, right=False).astype(str)
    if "reconstructed_cell_share" in e:
        e["classe_reconstruction"] = pd.cut(e["reconstructed_cell_share"].fillna(0), cfg.residuals.reconstructed_bins,
                                            right=False).astype(str)
    e["block"] = T.week_blocks(e["week_start"], cfg.uncertainty.block_weeks)
    return e


# =========================================================================== réestimations exploratoires
def refit_errors(panel, years: list[int], insample: bool) -> pd.DataFrame:
    """Méthodes A réestimées : hors échantillon (historique antérieur à l'émission) ou dans l'échantillon."""
    from periph.weekly.calendar_weeks import weeks_of_iso_year
    from periph.weekly.issuance import annual_issue, completed_weeks_mask
    from periph.weekly.models import make_model
    from periph.weekly.simulation import assert_before, history_frame, year_targets
    cfg = panel.cfg
    s = panel.art.settings
    w = s.weekly_forecast
    methods, _ = methods_of(panel)
    specs = [m for m in w.annual.methods if m.name in methods]
    start = pd.Timestamp(w.history_start or s.periods.development_start)
    weeks = panel.weeks
    frames = []
    for ap in panel.approaches():
        pol = panel.frame[panel.frame["approach"] == ap].copy()
        pol["y"] = pol["adaptive"]                     # niveau hebdomadaire de la politique (NaN si non retenu)
        pol["train_ok"] = pol["train_ok"].fillna(False).astype(bool) & np.isfinite(pol["y"])
        hist_all = history_frame(pol, weeks, start)
        units = list(pol.drop_duplicates("unit_id")[["unit_id", "direction"]].itertuples(index=False, name=None))
        fitted: dict[str, object] = {}                 # dans l'échantillon : un ajustement par méthode
        for year in years:
            yw = weeks_of_iso_year(weeks, year)
            if yw.empty:
                continue
            if insample:
                hist = hist_all[hist_all["iso_year"].isin(cfg.years)]
            else:
                cut = pd.Timestamp(annual_issue(year, w.issuance, s.time.source_timezone).cutoff_date)
                hist = hist_all[completed_weeks_mask(hist_all["week_start"], cut)]
                assert_before(hist["week_end"], cut, f"réestimation exploratoire {year}")
            if hist.empty:
                continue
            tg = year_targets(units, yw)
            obs = pol[pol["iso_year"] == year][["unit_id", "week_start", "adaptive", "observed_strict", "raw_coverage",
                                                "reconstructed_cell_share", "in_scope"]]
            for spec in specs:
                try:
                    if not insample or spec.name not in fitted:
                        fitted[spec.name] = make_model(spec.name, spec.kind, spec.params, w.min_history_weeks).fit(hist)
                    pred = fitted[spec.name].predict(tg)
                except Exception as exc:   # noqa: BLE001  (méthode non estimable sur cet historique)
                    pred = np.full(len(tg), np.nan)
                    panel.sources.setdefault("refit_errors", []).append(f"{ap} {year} {spec.name}: {exc}")
                r = tg[["unit_id", "direction", "iso_year", "iso_week", "week_start"]].assign(
                    approach=ap, method=spec.name, pred=pred)
                frames.append(r.merge(obs, on=["unit_id", "week_start"], how="inner"))
    if not frames:
        return pd.DataFrame()
    e = pd.concat(frames, ignore_index=True)
    e = e[e["in_scope"].fillna(False).astype(bool)]
    e["actual"] = e[cfg.data.main_series if cfg.data.main_series in e else "adaptive"]
    e = e[np.isfinite(e["actual"]) & np.isfinite(e["pred"])]
    key = ["approach", "unit_id", "week_start"]
    ok = e.pivot_table(index=key, columns="method", values="pred").dropna(axis=1, how="all").notna().all(axis=1)
    e = e.merge(ok[ok].reset_index()[key], on=key, how="inner")     # population identique pour toutes les méthodes
    return _context(e.rename(columns={"raw_coverage": "coverage"}), panel)


# =========================================================================== bloc
def build(w, panel) -> None:
    cfg = panel.cfg
    methods, ref = methods_of(panel)
    w.p(f"Méthodes A analysées : {', '.join(methods)} ; référence : {ref}. L'erreur est prévision - réel, en points "
        "de taux d'occupation ; elle est positive quand la méthode surestime.")
    res = w.safe("Erreurs hors échantillon de l'exécution", load_run_errors, panel)
    e, src = res if res is not None else (None, "")
    if e is not None and len(e):
        yrs = sorted(e["iso_year"].unique())
        w.p(f"Source des erreurs hors échantillon : {src}. Années cibles disponibles : "
            f"{', '.join(map(str, yrs))} ; {e['week_start'].nunique()} semaines, {e['unit_id'].nunique()} unités ; "
            "population identique pour toutes les méthodes (cibles où chaque méthode a une prévision).")
        w.find("oos_source", src)
        w.find("oos_years", [int(y) for y in yrs])
        w.safe("Métriques globales", _metrics, w, panel, e, methods, ref)
        w.safe("Décomposition des erreurs", _breakdowns, w, panel, e, methods, ref)
        w.safe("Pires semaines", _worst, w, panel, e, ref)
        w.safe("Autocorrélation des erreurs", _autocorr, w, panel, e, methods, ref)
        w.safe("Corrélations des erreurs entre cercles et tronçons", _cross_corr, w, panel, e, ref)
        w.safe("Information disponible avant et pendant l'année", _information, w, panel, e, methods, ref)
    else:
        w.unavailable("erreurs hors échantillon de l'exécution", "prévisions A ou cache d'évaluation introuvables "
                      "(lancer d'abord l'analyse de l'exécution : python -m periph analyse <dossier>)")
    comp = {}
    if e is not None and len(e):
        comp["hors échantillon (exécution)"] = e
    if list(cfg.residuals.refit_years):
        oos = w.safe("Réestimation exploratoire", refit_errors, panel, list(cfg.residuals.refit_years), False)
        if oos is not None and len(oos):
            comp["hors échantillon (réestimation exploratoire)"] = oos
            w.csv(oos.drop(columns=["block"]), "erreurs_reestimation_exploratoire",
                  "erreurs des méthodes A réestimées avant l'émission des années de réestimation")
    if cfg.residuals.insample:
        ins = w.safe("Résidus dans l'échantillon", refit_errors, panel, list(cfg.years), True)
        if ins is not None and len(ins):
            comp["dans l'échantillon (descriptif)"] = ins
    if comp:
        w.safe("Comparaison descriptif / hors échantillon", _compare_kinds, w, panel, comp, methods, ref)
    w.methods([
        "Métriques : biais (erreur moyenne), MAE, RMSE, erreur absolue médiane, écart-type, asymétrie, quantiles "
        "5-25-50-75-95 % de l'erreur, 90e centile de l'erreur absolue ; effectifs = unités-semaines.",
        f"IC à {cfg.uncertainty.ci_level:.0%} par bootstrap en grappes de {cfg.uncertainty.block_weeks} semaines "
        "consécutives (toutes unités d'une semaine dans la même grappe : dépendance temporelle et spatiale) ; écarts "
        f"de MAE appariés à la référence ; q-valeurs de Benjamini-Hochberg (seuil {cfg.stats.fdr_alpha}).",
        "ACF et PACF (Durbin-Levinson) par unité et par année, sur une grille hebdomadaire régulière (semaines non "
        "comparables = manquantes, décalages réels) ; les séries de deux unités ou de deux années ne sont jamais "
        "concaténées ; moyenne des ACF des unités ; test de Ljung-Box par unité-année, q-valeurs BH.",
        "Information avant l'année : le biais d'une unité l'année N-1 (connu à l'émission) prédit-il son biais en N ? "
        "Information pendant l'année : autocorrélation des erreurs à 1-4 semaines et lien entre le biais du premier "
        "trimestre et celui du reste de l'année (exploitables par une correction en cours d'année).",
        "Réestimation exploratoire : méthodes et paramètres de la configuration de l'exécution, historique de la "
        "politique d'apprentissage antérieur à la date d'émission initiale de l'année, sans désagrégation ni facteur "
        "d'appariement (comparaison au niveau hebdomadaire de la série principale) : non comparable terme à terme "
        "aux erreurs de l'exécution.",
        "Résidus dans l'échantillon : méthodes ajustées sur toute la période ; mesure descriptive de l'ajustement, "
        "optimiste par construction, à ne pas confondre avec une erreur de prévision."])
    w.warn("Les erreurs hors échantillon de l'exécution ne couvrent que les années de validation : effectif "
           "d'années très faible, toute conclusion sur la stabilité annuelle des erreurs reste fragile.")


# =========================================================================== métriques
def _metrics(w, panel, e, methods, ref) -> None:
    cfg = panel.cfg
    u = cfg.uncertainty
    w.heading("Erreurs hors échantillon : métriques globales")
    m = T.metrics_by(e, ["approach", "direction", "method"])
    w.table(m[["approach", "direction", "method", "n", "mean_error", "mae", "rmse", "median_ae", "std", "skew", "q05",
               "q50", "q95", "p90_ae"]], "Erreurs des méthodes A par approche et par sens (population identique)",
            "metriques_globales", index_columns=3)
    my = T.metrics_by(e, ["approach", "direction", "iso_year", "method"])
    w.table(my[["approach", "direction", "iso_year", "method", "n", "mean_error", "mae", "rmse", "median_ae"]],
            "Stabilité entre années : métriques par année cible", "metriques_par_annee", index_columns=4, max_rows=60)
    rows = []
    for (ap, d), g in e.groupby(["approach", "direction"]):
        base = g[g["method"] == ref].set_index(["unit_id", "week_start"])
        for mth in methods:
            gm = g[g["method"] == mth].set_index(["unit_id", "week_start"])
            j = base[["abs_err", "block"]].join(gm[["abs_err"]], rsuffix="_m", how="inner")
            lo, hi, _ = T.cluster_bootstrap(gm["abs_err"], gm["block"], "mean", u.n_boot, u.seed, u.ci_level)
            row = {"approach": ap, "direction": d, "method": mth, "n": len(gm), "mae": gm["abs_err"].mean(),
                   "mae_ic_bas": lo, "mae_ic_haut": hi}
            if mth != ref:
                diff = (j["abs_err_m"] - j["abs_err"]).to_numpy()
                dl, dh, p = T.cluster_bootstrap(diff, j["block"].to_numpy(), "mean", u.n_boot, u.seed, u.ci_level)
                row.update(ecart_mae_vs_ref=diff.mean(), ecart_ic_bas=dl, ecart_ic_haut=dh, p_boot=p)
            rows.append(row)
    c = pd.DataFrame(rows)
    c["q_bh"] = T.bh_fdr(c.get("p_boot", pd.Series(np.nan, index=c.index)).to_numpy())
    w.table(c, f"MAE et écart apparié à la référence ({ref}), IC par bootstrap en blocs de semaines",
            "mae_ic_ecart_reference", index_columns=3)
    w.find("oos_mae", {f"{r.approach}|{r.direction}|{r.method}": r.mae for r in c.itertuples()})
    w.find("oos_bias", {f"{r.approach}|{r.direction}|{r.method}": r.mean_error for r in m.itertuples()})
    sig = c[(c["q_bh"] <= cfg.stats.fdr_alpha) & c["ecart_mae_vs_ref"].notna()] if "ecart_mae_vs_ref" in c else c.iloc[:0]
    w.find("oos_mae_diff_significant", [f"{r.approach}|{r.direction}|{r.method}: {r.ecart_mae_vs_ref:+.3f}"
                                        for r in sig.itertuples()])
    w.find("oos_bias_by_year", {f"{r.approach}|{r.direction}|{r.iso_year}|{r.method}": r.mean_error
                                for r in my.itertuples()})
    # Figure : distributions des erreurs par méthode.
    aps = [a for a in ("ring", "segment") if a in set(e["approach"])]
    dirs = [d for d in ("PI", "PE") if d in set(e["direction"])]
    fig, axes = S.figure(len(aps), len(dirs), height=2.8 * len(aps) + 0.8, sharey="row")
    for i, ap in enumerate(aps):
        for j, d in enumerate(dirs):
            ax = axes[i, j]
            g = e[(e["approach"] == ap) & (e["direction"] == d)]
            data = [g.loc[g["method"] == mth, "err"].dropna().to_numpy() for mth in methods]
            bp = ax.boxplot(data, positions=range(len(methods)), widths=0.6, showfliers=False, patch_artist=True)
            for k, patch in enumerate(bp["boxes"]):
                patch.set_facecolor(method_color(methods, methods[k]))
                patch.set_alpha(0.55)
            for k, mth in enumerate(methods):
                ax.plot(k, np.nanmean(data[k]) if len(data[k]) else np.nan, "D", color="#111111", ms=4,
                        label="moyenne (biais)" if k == 0 else None)
            ax.axhline(0, color="#888888", lw=0.6)
            ax.set_xticks(range(len(methods)), [m.replace("_", "\n") for m in methods], fontsize=6)
            S.labels(ax, f"{'Cercles' if ap == 'ring' else 'Tronçons'} — {d} (n = {len(g) // max(len(methods), 1)})",
                     "", "erreur (points de k)")
    S.suptitle(fig, "Distribution des erreurs hors échantillon des méthodes A",
               "boîtes : quartiles, moustaches 1,5 x IQR, valeurs extrêmes masquées ; losange : biais")
    S.legend_below(fig, axes, ncol=1)
    w.fig(fig, "distribution_erreurs_methodes", "Distribution des erreurs (prévision - réel) par méthode, approche "
          "et sens, sur la population commune des années de validation.", legend_rows=1)


# =========================================================================== décompositions
def _breakdowns(w, panel, e, methods, ref) -> None:
    cfg = panel.cfg
    u = cfg.uncertainty
    w.heading("Erreurs selon la semaine, le calendrier, la congestion et la qualité")
    dims = {"semaine ISO": "iso_week", "mois": "month", "saison": "season", "catégorie de vacances":
            "vacation_week_category", "type de vacances": "vacation_type", "férié en semaine": "has_holiday_weekday",
            "férié le week-end": "has_holiday_weekend", "pont": "has_bridge", "pont scolaire": "has_school_bridge",
            "position du férié": "holiday_position", "classe de congestion": "congestion_class",
            "couverture observée": "classe_couverture", "part de cellules reconstruites": "classe_reconstruction"}
    dims = {k: v for k, v in dims.items() if v in e}
    rows = []
    for lab, col in dims.items():
        t = T.metrics_by(e, ["approach", "direction", "method", col])
        rows.append(t.rename(columns={col: "modalite"}).assign(dimension=lab, modalite=lambda x: x["modalite"].astype(str)))
    allm = pd.concat(rows, ignore_index=True)
    w.csv(allm, "erreurs_par_dimension", "métriques d'erreur par dimension (semaine, mois, calendrier, congestion, "
          "qualité), méthode, approche et sens")
    # Tableau principal : référence, cercles, dimensions catégorielles hors semaine ISO, avec IC du biais.
    rr = []
    er = e[e["method"] == ref]
    for lab, col in dims.items():
        if col == "iso_week":
            continue
        for (ap, d, mod), g in er.groupby(["approach", "direction", col], dropna=False):
            if ap != "ring":
                continue
            lo, hi, p = T.cluster_bootstrap(g["err"], g["block"], "mean", u.n_boot, u.seed, u.ci_level)
            rr.append({"dimension": lab, "modalite": str(mod), "direction": d, "n": len(g), "biais": g["err"].mean(),
                       "biais_ic_bas": lo, "biais_ic_haut": hi, "mae": g["abs_err"].mean(), "p_boot": p,
                       "petit_effectif": len(g) < cfg.stats.min_weeks})
    if rr:
        r = pd.DataFrame(rr)
        r["q_bh"] = T.bh_fdr(r["p_boot"].to_numpy())
        w.table(r, f"Biais et MAE de la référence ({ref}) par modalité, cercles (q-valeurs BH sur l'ensemble du "
                "tableau ; petits effectifs signalés)", "erreurs_reference_par_modalite_cercles", index_columns=3,
                max_rows=70)
        top = r[(r["q_bh"] <= cfg.stats.fdr_alpha) & ~r["petit_effectif"]]
        w.find("bias_significant_modalities", [f"{x.dimension}={x.modalite} {x.direction}: {x.biais:+.2f}"
                                               for x in top.itertuples()])
    seg = er[er["approach"] == "segment"]
    if len(seg):
        t = T.metrics_by(seg, ["direction", "classe_reconstruction"]) if "classe_reconstruction" in seg else None
        if t is not None:
            w.table(t[["direction", "classe_reconstruction", "n", "mean_error", "mae", "rmse", "median_ae"]],
                    f"Erreurs de la référence ({ref}) sur les tronçons selon la part de cellules reconstruites de la "
                    "semaine cible", "erreurs_troncons_reconstruction", index_columns=2)
        rho = seg.groupby("unit_id").agg(mae=("abs_err", "mean"), rec=("reconstructed_cell_share", "mean")) \
            if "reconstructed_cell_share" in seg else None
        if rho is not None and len(rho) > 3:
            r_, n_ = T.pair_corr(rho["mae"], rho["rec"], "spearman")
            w.find("segment_mae_vs_reconstruction_spearman", {"rho": r_, "n": n_})
    # Figure : erreur par semaine ISO (cercles, référence et autres méthodes).
    ring = e[e["approach"] == "ring"]
    if ring.empty:
        ring = e
    dirs = [d for d in ("PI", "PE") if d in set(ring["direction"])]
    fig, axes = S.figure(len(dirs), 1, height=2.6 * len(dirs) + 0.9, sharex=True)
    for ax, d in zip(axes[:, 0], dirs):
        g = ring[ring["direction"] == d]
        for mth in methods:
            s = g[g["method"] == mth].groupby("iso_week")["err"].mean()
            ax.plot(s.index, s.to_numpy(), color=method_color(methods, mth), lw=1.6 if mth == ref else 0.9,
                    label=mth + (" (référence)" if mth == ref else ""))
        ax.axhline(0, color="#888888", lw=0.6)
        V.week_axis(ax)
        S.labels(ax, f"Sens {d}", "semaine ISO", "erreur moyenne (points de k)")
    yrs = ", ".join(map(str, sorted(ring["iso_year"].unique())))
    S.suptitle(fig, "Biais des prévisions A selon la semaine ISO", f"erreur moyenne des années {yrs} "
               f"({'cercles' if (ring['approach'] == 'ring').all() else 'unités'})")
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "erreurs_par_semaine_iso", "Erreur moyenne (prévision - réel) par semaine ISO et par méthode ; "
          "chaque point moyenne au plus quelques années : lecture qualitative.", legend_rows=2)
    # Figure : biais par modalité calendaire (référence, cercles, IC).
    if rr:
        r = pd.DataFrame(rr)
        keep = ["catégorie de vacances", "type de vacances", "férié en semaine", "pont", "classe de congestion",
                "part de cellules reconstruites"]
        r = r[r["dimension"].isin(keep) & ~r["petit_effectif"]]
        r = r[~r["modalite"].isin(["False", "nan", "None", ""])]
        if len(r):
            r["etiquette"] = r["dimension"] + " : " + r["modalite"]
            labels = list(dict.fromkeys(r["etiquette"]))
            fig, axes = S.figure(1, 1, height=max(3.0, 0.22 * len(labels) + 1.2))
            ax = axes[0, 0]
            for k, d in enumerate(dirs):
                g = r[r["direction"] == d].set_index("etiquette").reindex(labels)
                y = np.arange(len(labels)) + (k - 0.5) * 0.3
                ax.errorbar(g["biais"], y, xerr=[g["biais"] - g["biais_ic_bas"], g["biais_ic_haut"] - g["biais"]],
                            fmt="o", ms=3.5, color=V.direction_color(d), lw=0.9, label=d)
            ax.axvline(0, color="#888888", lw=0.6)
            ax.set_yticks(range(len(labels)), labels, fontsize=6)
            ax.invert_yaxis()
            S.labels(ax, "", "biais (points de k)", "")
            S.suptitle(fig, f"Biais de la référence ({ref}) selon le contexte de la semaine cible",
                       "cercles ; IC par bootstrap en blocs de semaines ; modalités à effectif suffisant")
            S.legend_below(fig, axes, ncol=2)
            w.fig(fig, "biais_par_contexte", "Biais moyen et intervalle de confiance de la méthode de référence par "
                  "modalité calendaire, de congestion et de qualité, pour chaque cercle.", legend_rows=1)


def _worst(w, panel, e, ref) -> None:
    cfg = panel.cfg
    n = cfg.residuals.worst_n
    er = e[e["method"] == ref]
    w.heading("Pires semaines")
    rows = []
    for (ap, d), g in er.groupby(["approach", "direction"]):
        if ap == "ring":
            top = g.nlargest(n, "abs_err")
        else:
            top = g.groupby(["week_start", "iso_year", "iso_week"]).agg(
                actual=("actual", "mean"), pred=("pred", "mean"), err=("err", "mean"), abs_err=("abs_err", "mean"),
                n_troncons=("unit_id", "nunique")).reset_index().nlargest(n, "abs_err")
            ctx = [c for c in ["vacation_week_category", "vacation_type", "has_holiday_weekday", "has_bridge",
                               "holiday_position"] if c in g]
            top = top.merge(g.drop_duplicates("week_start")[["week_start"] + ctx], on="week_start", how="left")
        rows.append(top.assign(approach=ap, direction=d))
    t = pd.concat(rows, ignore_index=True)
    cols = [c for c in ["approach", "direction", "week_start", "iso_year", "iso_week", "actual", "pred", "err",
                        "n_troncons", "vacation_week_category", "vacation_type", "has_holiday_weekday", "has_bridge",
                        "holiday_position", "coverage", "reconstructed_cell_share"] if c in t]
    t = t[cols]
    t["week_start"] = t["week_start"].dt.date
    w.table(t[t["approach"] == "ring"], f"Semaines où l'erreur absolue de la référence ({ref}) est la plus forte, "
            f"par cercle ({n} par sens)", "pires_semaines_cercles", index_columns=3, max_rows=2 * n + 2)
    w.csv(t, "pires_semaines", "pires semaines par approche et sens (moyenne des tronçons pour l'approche tronçon)")
    rg = t[t["approach"] == "ring"]
    if len(rg) and "vacation_week_category" in rg:
        w.find("worst_weeks_categories", rg["vacation_week_category"].astype(str).value_counts().to_dict())
        w.find("worst_weeks_iso", sorted(set(int(x) for x in rg["iso_week"])))


def _autocorr(w, panel, e, methods, ref) -> None:
    cfg = panel.cfg
    L = cfg.residuals.acf_max_lag
    rows, lb = [], []
    for (ap, d, mth, u, y), g in e.groupby(["approach", "direction", "method", "unit_id", "iso_year"]):
        s = T.regular_series(g["week_start"], g["err"].to_numpy())
        if np.isfinite(s.to_numpy()).sum() < max(10, L + 2):
            continue
        r, npairs = T.acf(s.to_numpy(), L)
        pr = T.pacf_from_acf(r)
        q, p, h = T.ljung_box(r, npairs, int(np.isfinite(s.to_numpy()).sum()))
        lb.append({"approach": ap, "direction": d, "method": mth, "unit_id": u, "iso_year": y, "Q": q, "p": p, "h": h})
        for k in range(L):
            rows.append({"approach": ap, "direction": d, "method": mth, "lag": k + 1, "acf": r[k], "pacf": pr[k],
                         "paires": npairs[k], "unit_id": u, "iso_year": y})
    a = pd.DataFrame(rows)
    if a.empty:
        w.unavailable("autocorrélation des erreurs", "séries d'erreurs trop courtes")
        return
    agg = a.groupby(["approach", "direction", "method", "lag"]).agg(
        acf_moyenne=("acf", "mean"), acf_q25=("acf", lambda x: x.quantile(0.25)), acf_q75=("acf", lambda x: x.quantile(0.75)),
        pacf_moyenne=("pacf", "mean"), series=("acf", "count"), paires_moy=("paires", "mean")).reset_index()
    w.heading("Autocorrélation des erreurs")
    w.table(agg[(agg["method"] == ref) & (agg["lag"] <= 4)], f"ACF et PACF moyennes des erreurs de la référence "
            f"({ref}) par unité-année, décalages 1 à 4 semaines", "acf_erreurs_reference", index_columns=4)
    w.csv(agg, "acf_pacf_erreurs", "ACF et PACF moyennes par approche, sens, méthode et décalage")
    lbd = pd.DataFrame(lb)
    lbd["q_bh"] = T.bh_fdr(lbd["p"].to_numpy())
    s = lbd.groupby(["approach", "direction", "method"]).agg(
        series=("p", "count"), part_q_sous_seuil=("q_bh", lambda x: float((x <= cfg.stats.fdr_alpha).mean())),
        Q_median=("Q", "median")).reset_index()
    w.table(s, f"Test de Ljung-Box (décalages 1 à {L}) par unité-année : part des séries d'erreurs autocorrélées "
            "après correction BH", "ljung_box_erreurs", index_columns=3)
    a1 = agg[(agg["method"] == ref) & (agg["lag"] == 1)]
    w.find("acf_lag1_ref", {f"{r.approach}|{r.direction}": r.acf_moyenne for r in a1.itertuples()})
    w.find("ljung_box_share", {f"{r.approach}|{r.direction}|{r.method}": r.part_q_sous_seuil for r in s.itertuples()})
    # Figure ACF / PACF (référence).
    aps = [x for x in ("ring", "segment") if x in set(agg["approach"])]
    fig, axes = S.figure(len(aps), 2, height=2.6 * len(aps) + 0.8, sharey=True)
    for i, ap in enumerate(aps):
        for j, (col, lab) in enumerate((("acf_moyenne", "ACF"), ("pacf_moyenne", "PACF"))):
            ax = axes[i, j]
            for k, d in enumerate(("PI", "PE")):
                g = agg[(agg["approach"] == ap) & (agg["direction"] == d) & (agg["method"] == ref)]
                if g.empty:
                    continue
                x = g["lag"].to_numpy() + (k - 0.5) * 0.22
                ax.vlines(x, 0, g[col], color=V.direction_color(d), lw=2.2, label=d)
                if col == "acf_moyenne":
                    ax.vlines(x, g["acf_q25"], g["acf_q75"], color=V.direction_color(d), lw=0.7, alpha=0.6)
            n_eff = a[(a["approach"] == ap) & (a["method"] == ref)].groupby(["unit_id", "iso_year"])["paires"].max()
            nm = float(n_eff.median()) if len(n_eff) else np.nan
            if np.isfinite(nm) and nm > 0:
                ax.axhspan(-1.96 / np.sqrt(nm), 1.96 / np.sqrt(nm), color="#dddddd", lw=0, zorder=0)
            ax.axhline(0, color="#555555", lw=0.6)
            S.labels(ax, f"{'Cercles' if ap == 'ring' else 'Tronçons (moyenne des unités)'} — {lab}",
                     "décalage (semaines)", lab)
    S.suptitle(fig, f"Autocorrélation des erreurs de la référence ({ref})",
               "moyenne des ACF/PACF par unité-année ; trait fin : quartiles ; bande grise : ±1,96/√n (indicatif)")
    S.legend_below(fig, axes, ncol=2)
    w.fig(fig, "acf_pacf_erreurs", "Autocorrélations simple et partielle des erreurs hebdomadaires de la méthode de "
          "référence, calculées par unité et par année sur les décalages réels.", legend_rows=1)


def _cross_corr(w, panel, e, ref) -> None:
    cfg = panel.cfg
    er = e[e["method"] == ref]
    w.heading("Corrélation des erreurs entre cercles et entre tronçons")
    ring = er[er["approach"] == "ring"]
    rows = []
    for mth, g in e[e["approach"] == "ring"].groupby("method"):
        pv = g.pivot_table(index="week_start", columns="direction", values="err")
        if {"PI", "PE"} <= set(pv.columns):
            rp, n = T.pair_corr(pv["PI"], pv["PE"])
            rs, _ = T.pair_corr(pv["PI"], pv["PE"], "spearman")
            rows.append({"method": mth, "n_semaines": n, "pearson": rp, "spearman": rs})
    if rows:
        t = pd.DataFrame(rows)
        w.table(t, "Corrélation des erreurs hebdomadaires PI / PE (mêmes semaines)", "correlation_erreurs_PI_PE")
        w.find("pi_pe_error_corr", dict(zip(t["method"], t["pearson"])))
    seg = er[er["approach"] == "segment"]
    if seg.empty:
        return
    out = []
    ringp = ring.pivot_table(index="week_start", columns="direction", values="err") if len(ring) else None
    sp = cfg.spatial
    for d, g in seg.groupby("direction"):
        units = sorted(g["unit_id"].unique())
        wide = g.pivot_table(index="week_start", columns="unit_id", values="err").reindex(columns=units)
        minc = max(10, min(sp.min_common_weeks, len(wide) // 2))
        c, n = T.corr_matrix(wide, "pearson", minc)
        c = c.where(n >= minc)
        dist = topological_distance(panel.topo, units)
        i, j = np.triu_indices(len(units), 1)
        cv, dv = c.to_numpy()[i, j], dist[i, j]
        cls = np.select([dv <= sp.neighbour_max_distance, dv >= sp.far_min_distance], ["voisins", "éloignés"],
                        "intermédiaires")
        for k in ("voisins", "intermédiaires", "éloignés"):
            v = cv[(cls == k) & np.isfinite(cv)]
            out.append({"direction": d, "classe": k, "paires": len(v), "corr_mediane": np.median(v) if len(v) else np.nan,
                        "q25": np.quantile(v, 0.25) if len(v) else np.nan, "q75": np.quantile(v, 0.75) if len(v) else np.nan})
        if ringp is not None and d in ringp:
            rc = [T.pair_corr(wide[u], ringp[d].reindex(wide.index))[0] for u in units]
            out.append({"direction": d, "classe": "tronçon / cercle", "paires": int(np.isfinite(rc).sum()),
                        "corr_mediane": np.nanmedian(rc), "q25": np.nanquantile(rc, 0.25), "q75": np.nanquantile(rc, 0.75)})
    t = pd.DataFrame(out)
    w.table(t, f"Corrélation des erreurs de la référence entre tronçons selon la distance topologique, et avec "
            "l'erreur du cercle (part commune des erreurs)", "correlation_erreurs_troncons", index_columns=2)
    w.find("segment_error_corr", {f"{r.direction}|{r.classe}": r.corr_mediane for r in t.itertuples()})


def _information(w, panel, e, methods, ref) -> None:
    cfg = panel.cfg
    w.heading("Information disponible avant l'année et pendant l'année")
    yb = e.groupby(["approach", "direction", "method", "unit_id", "iso_year"])["err"].mean().rename("biais").reset_index()
    rows = []
    for (ap, d, mth), g in yb.groupby(["approach", "direction", "method"]):
        pv = g.pivot_table(index="unit_id", columns="iso_year", values="biais")
        ys = sorted(pv.columns)
        for a, b in zip(ys[:-1], ys[1:]):
            r, n = T.pair_corr(pv[a], pv[b])
            same = float((np.sign(pv[a]) == np.sign(pv[b]))[pv[[a, b]].notna().all(axis=1)].mean()) \
                if pv[[a, b]].notna().all(axis=1).any() else np.nan
            rows.append({"approach": ap, "direction": d, "method": mth, "type": "avant l'année",
                         "mesure": f"corr. biais {a} -> biais {b} entre unités", "valeur": r, "n": n,
                         "part_meme_signe": same})
    q = e.assign(trim=np.where(e["iso_week"] <= 13, "T1", "reste"))
    qb = q.groupby(["approach", "direction", "method", "unit_id", "iso_year", "trim"])["err"].mean().unstack("trim")
    if {"T1", "reste"} <= set(qb.columns):
        for (ap, d, mth), g in qb.reset_index().groupby(["approach", "direction", "method"]):
            r, n = T.pair_corr(g["T1"], g["reste"])
            same = float((np.sign(g["T1"]) == np.sign(g["reste"]))[g[["T1", "reste"]].notna().all(axis=1)].mean())
            rows.append({"approach": ap, "direction": d, "method": mth, "type": "pendant l'année",
                         "mesure": "corr. biais T1 (sem. 1-13) -> biais du reste de l'année (unités-années)",
                         "valeur": r, "n": n, "part_meme_signe": same})
    t = pd.DataFrame(rows)
    w.p("Une corrélation positive entre le biais d'une période et celui de la période suivante signale une erreur "
        "persistante de niveau, qu'une information disponible à l'émission (biais de l'année précédente) ou en cours "
        "d'année (biais récent) pourrait réduire ; avec deux années de validation, la mesure « avant l'année » "
        "repose sur une seule paire d'années.")
    w.table(t[t["method"] == ref], f"Persistance du biais de la référence ({ref}) : information avant et pendant "
            "l'année", "information_avant_pendant_annee", index_columns=4)
    w.csv(t, "information_avant_pendant_annee_toutes_methodes", "persistance du biais pour chaque méthode")
    w.find("bias_persistence", {f"{r.approach}|{r.direction}|{r.type}|{r.mesure}": r.valeur
                                for r in t[t["method"] == ref].itertuples()})
    # Figure : biais par unité, première année vs seconde, et T1 vs reste.
    seg = yb[(yb["method"] == ref)]
    ys = sorted(seg["iso_year"].unique())
    if len(ys) >= 2:
        fig, axes = S.figure(1, 2, height=3.4)
        ax = axes[0, 0]
        for d in ("PI", "PE"):
            g = seg[(seg["direction"] == d) & (seg["approach"] == "segment")].pivot_table(index="unit_id",
                                                                                          columns="iso_year", values="biais")
            if len(g) and ys[-2] in g and ys[-1] in g:
                ax.scatter(g[ys[-2]], g[ys[-1]], s=10, color=V.direction_color(d), label=f"tronçons {d}")
        ax.axhline(0, color="#888888", lw=0.6)
        ax.axvline(0, color="#888888", lw=0.6)
        S.labels(ax, f"Biais annuel par tronçon : {ys[-2]} et {ys[-1]}", f"biais {ys[-2]} (points de k)",
                 f"biais {ys[-1]} (points de k)")
        ax = axes[0, 1]
        if {"T1", "reste"} <= set(qb.columns):
            g = qb.reset_index()
            g = g[(g["method"] == ref) & (g["approach"] == "segment")]
            for d in ("PI", "PE"):
                gd = g[g["direction"] == d]
                ax.scatter(gd["T1"], gd["reste"], s=10, color=V.direction_color(d), label=None)
        ax.axhline(0, color="#888888", lw=0.6)
        ax.axvline(0, color="#888888", lw=0.6)
        S.labels(ax, "Biais du 1er trimestre et du reste de l'année", "biais semaines 1-13 (points de k)",
                 "biais semaines 14+ (points de k)")
        S.suptitle(fig, f"Persistance des biais de la référence ({ref}) par tronçon",
                   "un point par tronçon (gauche) ou par tronçon-année (droite)")
        S.legend_below(fig, axes, ncol=2)
        w.fig(fig, "persistance_biais", "Biais annuels successifs (gauche) et biais du premier trimestre face au reste "
              "de l'année (droite), tronçons, méthode de référence.", legend_rows=1)


def _compare_kinds(w, panel, comp: dict, methods, ref) -> None:
    rows = []
    for kind, e in comp.items():
        m = T.metrics_by(e, ["approach", "direction", "method"])
        yrs = sorted(e["iso_year"].unique())
        rows.append(m.assign(type=kind, annees=f"{min(yrs)}-{max(yrs)}" if len(yrs) > 1 else str(yrs[0])))
    t = pd.concat(rows, ignore_index=True)
    w.heading("Résidus descriptifs et erreurs hors échantillon")
    w.p("Les résidus d'ajustement (méthodes estimées sur toute la période) mesurent ce qu'une méthode décrit ; "
        "les erreurs hors échantillon mesurent ce qu'elle prévoit. L'écart entre les deux indique le sur-ajustement "
        "potentiel. Les populations diffèrent entre lignes de types différents : comparer les méthodes au sein d'un "
        "même type.")
    w.table(t[["type", "annees", "approach", "direction", "method", "n", "mean_error", "mae", "rmse", "median_ae"]],
            "Erreurs selon le type d'évaluation (descriptif, hors échantillon exploratoire, hors échantillon de "
            "l'exécution)", "comparaison_descriptif_hors_echantillon", index_columns=5, max_rows=80)
    w.find("kinds_mae", {f"{r.type}|{r.approach}|{r.direction}|{r.method}": r.mae for r in t.itertuples()})
    ins = [k for k in comp if "dans" in k]
    if ins:
        e = comp[ins[0]]
        r = T.metrics_by(e, ["approach", "direction", "iso_year", "method"])
        w.csv(r, "residus_descriptifs_par_annee", "résidus dans l'échantillon par année (années atypiques visibles)")
