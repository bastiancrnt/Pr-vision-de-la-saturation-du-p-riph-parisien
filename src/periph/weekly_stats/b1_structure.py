"""Bloc 1 — Évolution structurelle du niveau de trafic (2020-2025, sous-période comparative).

Question : comment estimer le niveau structurel d'une année indépendamment de sa saisonnalité ?
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.weekly_stats import profiles as P
from periph.weekly_stats import tools as T
from periph.weekly_stats import viz as V
from periph.weekly_stats.data import SERIES_LABEL


def prepared(panel, approach: str, series: str | None = None, profile_years: list[int] | None = None):
    """Données d'une approche : y, z (normalisé), profil S, série désaisonnalisée y / S."""
    df = panel.data(approach, series)
    z, lev, prof = P.normalized_frame(df, panel.cfg, profile_years=profile_years)
    z = z.merge(prof, on=["unit_id", "iso_week"], how="left")
    z["deseason"] = z["y"] / z["S"]
    return z, lev, prof


def common_week_levels(df: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    """Moyenne annuelle sur les semaines ISO valides pour toutes les années `years` (par unité)."""
    d = df[df["iso_year"].isin(years) & np.isfinite(df["y"])]
    cnt = d.groupby(["unit_id", "iso_week"])["iso_year"].nunique()
    common = cnt[cnt == len(years)].reset_index()[["unit_id", "iso_week"]]
    m = d.merge(common, on=["unit_id", "iso_week"])
    out = m.groupby(["unit_id", "iso_year"])["y"].agg(level_common="mean", n_common="count").reset_index()
    return out


def build(w, panel) -> None:
    cfg = panel.cfg
    w.p("Ce bloc décrit le niveau moyen annuel du trafic et ses évolutions. Le niveau brut (moyenne des semaines "
        "valides) dépend des semaines présentes : une année privée de semaines d'été paraît plus chargée. Trois "
        "estimateurs sont donc comparés : moyenne brute, moyenne sur les semaines communes à toutes les années "
        "comparées, et niveau désaisonnalisé (moyenne de y / S(semaine), S = profil saisonnier multiplicatif estimé "
        f"sur {', '.join(map(str, cfg.profile_years()))}).")
    ctx = {}
    for a in panel.approaches():
        ctx[a] = w.safe(f"préparation des données ({a})", prepared, panel, a)
    if ctx.get("ring") is not None:
        w.safe("Niveaux annuels des cercles", _ring_levels, w, panel, ctx["ring"])
        w.safe("Évolutions interannuelles des cercles", _ring_changes, w, panel, ctx["ring"])
        w.safe("Décomposition des différences annuelles", _decomposition, w, panel, ctx["ring"])
        w.safe("Semaines et périodes atypiques", _atypical, w, panel, ctx["ring"])
        w.safe("Ruptures et tendances", _breaks_trends, w, panel, ctx["ring"])
    if ctx.get("segment") is not None:
        w.safe("Évolutions par tronçon", _segment_changes, w, panel, ctx["segment"])
    w.safe("Figure des niveaux annuels", _figure_levels, w, panel, ctx)
    w.safe("Sensibilité des niveaux annuels", _sensitivity, w, panel)
    w.methods([
        "Évolution absolue N/N-k = niveau(N) - niveau(N-k) (points de k) ; relative = niveau(N) / niveau(N-k) - 1.",
        "Semaines communes : semaines ISO valides dans les deux années comparées (comparaison appariée) ou dans "
        "toutes les années de l'ensemble (niveau « semaines communes ») ; effectifs indiqués.",
        f"Intervalles à {int(cfg.uncertainty.ci_level * 100)} % : bootstrap par blocs mobiles de "
        f"{cfg.uncertainty.block_weeks} semaines consécutives ({cfg.uncertainty.n_boot} tirages), qui respecte "
        "l'autocorrélation hebdomadaire ; les tronçons d'une même semaine ne sont jamais traités comme indépendants.",
        "Décomposition d'une différence annuelle (semaines communes, profils centrés p) : moyenne(d²) = moyenne(d)² "
        "[niveau] + (b - 1)² var(p_N-1) [amplitude, b = pente de p_N sur p_N-1] + var(e) [forme, résidu] ; la "
        "concentration est la part de var(e) portée par les 10 % de semaines les plus écartées (phénomène localisé).",
        f"Semaine atypique : |z robuste| > {cfg.structure.atypical_z} par rapport à la médiane et au MAD des années "
        f"comparatives (hors année examinée), sur le niveau brut et sur la forme normalisée ; épisode = au moins "
        f"{cfg.structure.atypical_min_run} semaines consécutives.",
        f"Ruptures : segmentation binaire de la série désaisonnalisée (moyenne par segment, longueur minimale "
        f"{cfg.structure.break_min_segment_weeks} semaines, au plus {cfg.structure.break_max_breaks} ruptures, pénalité "
        "BIC). Une rupture détectée est un changement statistique de niveau ; aucune cause n'est attribuée.",
        "Tendances : pente des moindres carrés de la série désaisonnalisée sur chaque fenêtre, IC par bootstrap par "
        "blocs de couples (date, valeur)."])
    w.warn("six années d'historique seulement, dont deux potentiellement atypiques : les tendances et ruptures "
           "reposent sur peu de cycles annuels et sont sensibles aux semaines manquantes.")


# =========================================================================== cercles
def _boot_mean_ci(values_by_week: pd.Series, cfg) -> tuple[float, float]:
    s = T.regular_series(values_by_week.index, values_by_week.to_numpy())
    u = cfg.uncertainty
    return T.block_bootstrap(s.to_numpy(), u.block_weeks, np.nanmean, u.n_boot, u.seed, u.ci_level)


def _ring_levels(w, panel, ctx) -> None:
    cfg = panel.cfg
    z, lev, _ = ctx
    rows = []
    cw_all = common_week_levels(z, cfg.years)
    cw_cmp = common_week_levels(z, cfg.comparison_years)
    for (d, y), g in z[np.isfinite(z["y"])].groupby(["direction", "iso_year"]):
        desc = T.describe(g["y"], (0.1, 0.25, 0.75, 0.9))
        lo, hi = _boot_mean_ci(g.set_index("week_start")["deseason"], cfg)
        rows.append({"direction": d, "iso_year": y, **{k: desc.get(k) for k in ("n", "mean", "median", "std", "q10",
                                                                                 "q25", "q75", "q90")},
                     "level_sa": g["deseason"].mean(), "level_sa_ci_low": lo, "level_sa_ci_high": hi})
    t = pd.DataFrame(rows)
    for name, cw in (("level_common_all", cw_all), ("level_common_comparison", cw_cmp)):
        c = cw.rename(columns={"unit_id": "direction", "level_common": name, "n_common": f"n_{name}"})
        t = t.merge(c, on=["direction", "iso_year"], how="left")
    w.heading("Niveaux annuels des cercles")
    w.table(t, "Niveau annuel par cercle (points de k) : statistiques des semaines valides, niveau désaisonnalisé "
            "avec IC bootstrap par blocs, moyennes sur semaines communes (toutes années / années comparatives)",
            "niveaux_annuels_cercles", index_columns=2, formats={"n": "int"})
    piv = t.pivot(index="iso_year", columns="direction", values="level_sa")
    if {"PI", "PE"} <= set(piv.columns):
        pp = pd.DataFrame({"iso_year": piv.index, "PI": piv["PI"].to_numpy(), "PE": piv["PE"].to_numpy(),
                           "écart PE - PI": (piv["PE"] - piv["PI"]).to_numpy(),
                           "rapport PE / PI": (piv["PE"] / piv["PI"]).to_numpy()})
        w.table(pp, "Comparaison des niveaux annuels désaisonnalisés PI et PE", "niveaux_PI_PE")
        w.find("pe_pi_ratio_by_year", dict(zip(pp["iso_year"].astype(str), pp["rapport PE / PI"])))
    w.find("ring_level_sa", {f"{r.direction}_{r.iso_year}": r.level_sa for r in t.itertuples()})
    w.find("ring_level_raw", {f"{r.direction}_{r.iso_year}": r.mean for r in t.itertuples()})
    ctx_levels = t
    w._ring_levels_table = ctx_levels


def _paired_change(g0: pd.DataFrame, g1: pd.DataFrame, cfg) -> dict:
    """Évolution appariée sur les semaines ISO communes (g1 = année N, g0 = année N-k) avec IC par blocs."""
    a = g0.set_index("iso_week")["y"]
    b = g1.set_index("iso_week")["y"]
    weeks = np.arange(1, 54)
    xa, xb = a.reindex(weeks).to_numpy("float64"), b.reindex(weeks).to_numpy("float64")
    ok = np.isfinite(xa) & np.isfinite(xb)
    if ok.sum() < 4:
        return {"n_common": int(ok.sum())}
    xa_, xb_ = np.where(ok, xa, np.nan), np.where(ok, xb, np.nan)
    u = cfg.uncertainty
    idx = T.block_indices(len(weeks), u.block_weeks, u.n_boot, u.seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = np.nanmean(xb_[idx], axis=1) - np.nanmean(xa_[idx], axis=1)
        rel = np.nanmean(xb_[idx], axis=1) / np.nanmean(xa_[idx], axis=1) - 1
    al = (1 - u.ci_level) / 2
    q = lambda v: (float(np.nanquantile(v, al)), float(np.nanquantile(v, 1 - al)))  # noqa: E731
    d_lo, d_hi = q(diff)
    r_lo, r_hi = q(rel)
    m0, m1 = np.nanmean(xa_), np.nanmean(xb_)
    return {"n_common": int(ok.sum()), "level_N-k": m0, "level_N": m1, "abs_change": m1 - m0, "abs_ci_low": d_lo,
            "abs_ci_high": d_hi, "rel_change": m1 / m0 - 1, "rel_ci_low": r_lo, "rel_ci_high": r_hi}


def _ring_changes(w, panel, ctx) -> None:
    cfg = panel.cfg
    z, lev, _ = ctx
    rows = []
    for d, gd in z[np.isfinite(z["y"])].groupby("direction"):
        lv = lev[lev["unit_id"] == d].set_index("iso_year")
        for y in cfg.years:
            for k in (1, 2):
                y0 = y - k
                if y0 not in cfg.years:
                    continue
                g1, g0 = gd[gd["iso_year"] == y], gd[gd["iso_year"] == y0]
                if g1.empty or g0.empty:
                    continue
                row = {"direction": d, "iso_year": y, "comparaison": f"N/N-{k}", "année_ref": y0,
                       **_paired_change(g0, g1, cfg)}
                for col, lab in (("level_raw_mean", "toutes_semaines"), ("level_season_adjusted", "desaisonnalise")):
                    if y in lv.index and y0 in lv.index:
                        row[f"rel_change_{lab}"] = lv.at[y, col] / lv.at[y0, col] - 1
                        row[f"abs_change_{lab}"] = lv.at[y, col] - lv.at[y0, col]
                rows.append(row)
    t = pd.DataFrame(rows)
    w.heading("Évolutions interannuelles (N/N-1, N/N-2)")
    w.p("La colonne `rel_change` compare les semaines ISO communes aux deux années (appariement) ; les colonnes "
        "`*_toutes_semaines` utilisent toutes les semaines disponibles de chaque année, `*_desaisonnalise` le niveau "
        "désaisonnalisé. Un écart entre ces trois mesures signale une sensibilité aux semaines manquantes.")
    w.table(t, "Évolutions des niveaux annuels des cercles (points de k et relatives) ; IC bootstrap par blocs sur "
            "les semaines communes", "evolutions_cercles", index_columns=3, max_rows=60,
            formats={"rel_change": "pct", "rel_ci_low": "pct", "rel_ci_high": "pct",
                     "rel_change_toutes_semaines": "pct", "rel_change_desaisonnalise": "pct", "n_common": "int"})
    yo = t[t["comparaison"] == "N/N-1"]
    w.find("ring_yoy_rel_common", {f"{r.direction}_{r.iso_year}": r.rel_change for r in yo.itertuples()})
    w.find("ring_yoy_ci_excludes_0", {f"{r.direction}_{r.iso_year}": bool(r.rel_ci_low > 0 or r.rel_ci_high < 0)
                                      for r in yo.itertuples() if np.isfinite(r.rel_ci_low)})


def _decomposition(w, panel, ctx) -> None:
    cfg = panel.cfg
    z, _, _ = ctx
    rows, top = [], []
    for d, gd in z[np.isfinite(z["y"])].groupby("direction"):
        pv = gd.pivot_table(index="iso_week", columns="iso_year", values="y")
        for y in cfg.years:
            y0 = y - 1
            if y not in pv.columns or y0 not in pv.columns:
                continue
            pair = pv[[y0, y]].dropna()
            if len(pair) < 8:
                continue
            a, b = pair[y0].to_numpy(), pair[y].to_numpy()
            dd = b - a
            pa, pb = a - a.mean(), b - b.mean()
            beta = float((pa * pb).sum() / (pa ** 2).sum()) if (pa ** 2).sum() > 0 else np.nan
            e = pb - beta * pa
            msd = float((dd ** 2).mean())
            lvl, amp, shp = dd.mean() ** 2, (beta - 1) ** 2 * (pa ** 2).mean(), (e ** 2).mean()
            k10 = max(1, int(np.ceil(0.1 * len(e))))
            order = np.argsort(-np.abs(e))
            conc = float((e[order[:k10]] ** 2).sum() / max((e ** 2).sum(), 1e-12))
            r, _ = T.pair_corr(a, b)
            rows.append({"direction": d, "iso_year": y, "année_ref": y0, "n_semaines_communes": len(pair),
                         "écart_moyen": dd.mean(), "rapport_niveaux": b.mean() / a.mean(),
                         "rapport_amplitudes": pb.std() / pa.std() if pa.std() > 0 else np.nan, "pente_b": beta,
                         "corr_profils": r, "rmse_forme": float(np.sqrt(shp)), "part_niveau": lvl / msd,
                         "part_amplitude": amp / msd, "part_forme": shp / msd, "concentration_top10": conc})
            for i in order[:3]:
                top.append({"direction": d, "iso_year": y, "iso_week": int(pair.index[i]), "écart_forme": float(e[i])})
    t = pd.DataFrame(rows)
    w.heading("Nature des différences annuelles : niveau, amplitude, forme, phénomènes localisés")
    w.table(t, "Décomposition de l'écart quadratique moyen entre deux années successives (cercles, semaines "
            "communes) : parts niveau / amplitude / forme, et concentration de la composante de forme sur 10 % des "
            "semaines", "decomposition_differences_annuelles", index_columns=2,
            formats={"part_niveau": "pct", "part_amplitude": "pct", "part_forme": "pct", "concentration_top10": "pct"})
    if len(top):
        w.table(pd.DataFrame(top), "Semaines contribuant le plus à la composante de forme (3 par comparaison)",
                "semaines_ecarts_forme", index_columns=2, max_rows=40)
    if len(t):
        w.find("decomposition_median_shares", {"niveau": t["part_niveau"].median(),
                                               "amplitude": t["part_amplitude"].median(),
                                               "forme": t["part_forme"].median(),
                                               "concentration": t["concentration_top10"].median()})
        w.find("decomposition_by_year", {f"{r.direction}_{r.iso_year}": {"niveau": r.part_niveau,
                                         "amplitude": r.part_amplitude, "forme": r.part_forme}
                                         for r in t.itertuples()})


def _atypical(w, panel, ctx) -> None:
    cfg = panel.cfg
    z, _, _ = ctx
    s = cfg.structure
    rows, episodes = [], []
    for d, gd in z[np.isfinite(z["y"])].groupby("direction"):
        for col, lab in (("y", "niveau brut"), ("z", "forme normalisée")):
            pv = gd.pivot_table(index="iso_week", columns="iso_year", values=col)
            for y in cfg.years:
                if y not in pv.columns:
                    continue
                ref = [c for c in cfg.comparison_years if c != y and c in pv.columns]
                if len(ref) < 2:
                    continue
                med = pv[ref].median(axis=1)
                mad = (pv[ref].sub(med, axis=0)).abs().median(axis=1) * 1.4826
                floor = np.nanmedian(mad.to_numpy()) if np.isfinite(mad).any() else np.nan
                scale = np.maximum(mad.fillna(floor), floor)
                zz = (pv[y] - med) / scale
                valid = zz.notna()
                flag = (zz.abs() > s.atypical_z) & valid
                rows.append({"direction": d, "mesure": lab, "iso_year": y, "semaines_valides": int(valid.sum()),
                             "semaines_atypiques": int(flag.sum()), "part_atypique": flag.sum() / max(valid.sum(), 1),
                             "z_median": float(zz.median()), "z_abs_p90": float(zz.abs().quantile(0.9))})
                wk = flag.index.to_numpy()[flag.to_numpy()]
                if len(wk):
                    runs = np.split(wk, np.flatnonzero(np.diff(wk) != 1) + 1)
                    for r_ in runs:
                        if len(r_) >= s.atypical_min_run:
                            episodes.append({"direction": d, "mesure": lab, "iso_year": y, "semaine_debut": int(r_[0]),
                                             "semaine_fin": int(r_[-1]), "longueur": len(r_),
                                             "z_moyen": float(zz.loc[r_].mean())})
    t = pd.DataFrame(rows)
    w.heading("Années et périodes atypiques")
    w.p(f"Les années {', '.join(map(str, cfg.period.atypical_candidate_years))} sont examinées sans hypothèse "
        "préalable : une semaine est atypique si son écart à la médiane des années comparatives dépasse le seuil "
        "robuste. Les épisodes listés sont des constats statistiques ; leur attribution à un événement (crise "
        "sanitaire, travaux, réglementation) n'est pas établie par ce calcul.")
    w.table(t, "Semaines atypiques par année (référence : médiane et MAD des années comparatives, année examinée "
            "exclue)", "semaines_atypiques_par_annee", index_columns=3, formats={"part_atypique": "pct"})
    if episodes:
        w.table(pd.DataFrame(episodes), "Épisodes atypiques (semaines consécutives)", "episodes_atypiques",
                index_columns=3, max_rows=40)
    for lab in ("niveau brut", "forme normalisée"):
        sub = t[t["mesure"] == lab]
        w.find(f"atypical_share_{'level' if lab == 'niveau brut' else 'shape'}",
               {f"{r.direction}_{r.iso_year}": r.part_atypique for r in sub.itertuples()})


def _breaks_trends(w, panel, ctx) -> None:
    cfg = panel.cfg
    z, _, _ = ctx
    s = cfg.structure
    u = cfg.uncertainty
    brk, trends = [], []
    series = {}
    for d, gd in z[np.isfinite(z["deseason"])].groupby("direction"):
        gd = gd.sort_values("week_start")
        vals = gd["deseason"].to_numpy()
        dates = gd["week_start"].to_numpy()
        bk = T.binary_segmentation(vals, s.break_min_segment_weeks, s.break_max_breaks, s.break_penalty_factor)
        bounds = [0] + bk + [len(vals)]
        segs = []
        for i in range(len(bounds) - 1):
            seg = vals[bounds[i]:bounds[i + 1]]
            segs.append((dates[bounds[i]], dates[bounds[i + 1] - 1], seg.mean()))
        for i, b in enumerate(bk):
            brk.append({"direction": d, "date_rupture": pd.Timestamp(dates[b]), "moyenne_avant": segs[i][2],
                        "moyenne_apres": segs[i + 1][2], "saut": segs[i + 1][2] - segs[i][2],
                        "saut_relatif": segs[i + 1][2] / segs[i][2] - 1,
                        "semaines_avant": bounds[i + 1] - bounds[i], "semaines_apres": bounds[i + 2] - bounds[i + 1]})
        series[d] = (gd, segs)
        reg = T.regular_series(gd["week_start"], gd["deseason"])
        for a, b in s.trend_windows:
            m = (reg.index.year >= a) & (reg.index <= pd.Timestamp(f"{b}-12-31"))
            x = reg[m]
            if x.notna().sum() < 26:
                continue
            t_years = ((x.index - x.index[0]).days / 365.25).to_numpy()
            yv = x.to_numpy()
            slope = T.ols_slope(t_years, yv)
            idx = T.block_indices(len(yv), u.block_weeks, u.n_boot, u.seed)
            boots = np.array([T.ols_slope(t_years[i], yv[i]) for i in idx])
            boots = boots[np.isfinite(boots)]
            al = (1 - u.ci_level) / 2
            mean = np.nanmean(yv)
            trends.append({"direction": d, "fenêtre": f"{a}-{b}", "semaines": int(x.notna().sum()),
                           "pente_points_par_an": slope, "pente_ci_low": np.quantile(boots, al) if len(boots) else np.nan,
                           "pente_ci_high": np.quantile(boots, 1 - al) if len(boots) else np.nan,
                           "pente_relative_par_an": slope / mean if mean else np.nan})
    w.heading("Ruptures structurelles potentielles et tendances")
    if brk:
        w.table(pd.DataFrame(brk), "Ruptures de niveau détectées sur la série désaisonnalisée des cercles (segmentation "
                "binaire, pénalité BIC)", "ruptures_cercles", formats={"date_rupture": "date", "saut_relatif": "pct"})
    else:
        w.p("Aucune rupture de niveau ne dépasse la pénalité sur la série désaisonnalisée des cercles.")
    tt = pd.DataFrame(trends)
    w.table(tt, "Tendances linéaires de la série désaisonnalisée des cercles selon la fenêtre (IC bootstrap par "
            "blocs)", "tendances_cercles", index_columns=2, formats={"pente_relative_par_an": "pct"})
    w.find("ring_breaks", [{"direction": r["direction"], "date": str(r["date_rupture"].date()),
                            "saut_relatif": r["saut_relatif"]} for r in brk])
    w.find("ring_trends", {f"{r.direction}_{r.fenêtre}": {"pente_rel": r.pente_relative_par_an,
                           "ci_excludes_0": bool(r.pente_ci_low > 0 or r.pente_ci_high < 0)} for r in tt.itertuples()}
           if len(tt) else {})
    # Figure : série désaisonnalisée, segments de niveau et tendance de la sous-période comparative.
    dirs = list(series)
    fig, axes = S.figure(len(dirs), 1, height=2.4 * len(dirs) + 0.9, sharex=True)
    for ax, d in zip(axes[:, 0], dirs):
        gd, segs = series[d]
        reg = T.regular_series(gd["week_start"], gd["deseason"])
        ax.plot(reg.index, reg.to_numpy(), color=V.direction_color(d), lw=0.9, label="série désaisonnalisée y / S")
        for i, (a0, b0, m) in enumerate(segs):
            ax.plot([a0, b0], [m, m], color="#c92a2a", lw=1.6, label="niveau par segment (ruptures)" if i == 0 else None)
        c0, c1 = min(cfg.comparison_years), max(cfg.comparison_years)
        x = reg[(reg.index.year >= c0) & (reg.index.year <= c1)]
        if x.notna().sum() > 10:
            ty = ((x.index - x.index[0]).days / 365.25).to_numpy()
            sl = T.ols_slope(ty, x.to_numpy())
            fit = np.nanmean(x.to_numpy()) + sl * (ty - np.nanmean(ty[np.isfinite(x.to_numpy())]))
            ax.plot(x.index, fit, color="#111111", ls="--", lw=1.0, label=f"tendance linéaire {c0}-{c1}")
        S.labels(ax, f"Cercle {d}", "semaine (lundi)", "k désaisonnalisé (%)")
    S.suptitle(fig, "Niveau désaisonnalisé des cercles : ruptures de niveau et tendance",
               f"{min(cfg.years)}-{max(cfg.years)} ; série {cfg.data.main_series} ; trous = semaines non disponibles")
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "ruptures_tendances_cercles", "Série hebdomadaire désaisonnalisée des cercles (y divisé par le profil "
          "saisonnier), niveaux moyens entre ruptures détectées et tendance linéaire de la sous-période comparative.",
          legend_rows=1)


# =========================================================================== tronçons
def _segment_changes(w, panel, ctx) -> None:
    cfg = panel.cfg
    z, lev, _ = ctx
    lv = lev[lev["reliable"]]
    pv = lv.pivot_table(index=["unit_id", "direction"], columns="iso_year", values="level_season_adjusted")
    rows, dist = [], []
    for y in cfg.years:
        for k in (1, 2):
            if y not in pv.columns or (y - k) not in pv.columns:
                continue
            ch = (pv[y] / pv[y - k] - 1).dropna()
            for d, g in ch.groupby(level="direction"):
                desc = T.describe(g, (0.1, 0.25, 0.5, 0.75, 0.9))
                rows.append({"direction": d, "iso_year": y, "comparaison": f"N/N-{k}", "troncons": desc["n"],
                             "moyenne": desc.get("mean"), "mediane": desc.get("median"), "ecart_type": desc.get("std"),
                             "q10": desc.get("q10"), "q25": desc.get("q25"), "q75": desc.get("q75"),
                             "q90": desc.get("q90"), "part_hausse": float((g > 0).mean())})
                if k == 1:
                    dist.append(pd.DataFrame({"direction": d, "iso_year": y, "unit_id": g.index.get_level_values(0),
                                              "rel_change": g.to_numpy()}))
    t = pd.DataFrame(rows)
    w.heading("Distribution des évolutions annuelles par tronçon")
    w.p("Évolution relative du niveau désaisonnalisé de chaque tronçon (années dont le niveau est fiable : au moins "
        f"{cfg.data.min_weeks_per_year} semaines valides). La dispersion entre tronçons indique si les évolutions sont "
        "communes au cercle ou localisées.")
    w.table(t, "Évolutions relatives des niveaux désaisonnalisés des tronçons : distribution entre tronçons",
            "evolutions_troncons_distribution", index_columns=3, max_rows=40,
            formats={c: "pct" for c in ("moyenne", "mediane", "ecart_type", "q10", "q25", "q75", "q90", "part_hausse")})
    lv_out = lev.copy()
    w.csv(lv_out, "niveaux_annuels_troncons", "niveaux annuels par tronçon (brut, médian, désaisonnalisé, effectifs)")
    if dist:
        dd = pd.concat(dist, ignore_index=True)
        w.csv(dd, "evolutions_troncons", "évolution relative N/N-1 du niveau désaisonnalisé par tronçon")
        w._seg_changes = dd
        w.find("segment_yoy_iqr", {f"{r.direction}_{r.iso_year}": r.q75 - r.q25 for r in t.itertuples()
                                   if r.comparaison == "N/N-1"})


def _figure_levels(w, panel, ctx) -> None:
    cfg = panel.cfg
    t = getattr(w, "_ring_levels_table", None)
    seg = getattr(w, "_seg_changes", None)
    if t is None and seg is None:
        w.unavailable("figure des niveaux annuels", "niveaux non calculés")
        return
    fig, axes = S.figure(1, 2, height=3.4)
    ax = axes[0, 0]
    if t is not None:
        for i, d in enumerate(sorted(t["direction"].unique())):
            g = t[t["direction"] == d].sort_values("iso_year")
            off = -0.12 if i == 0 else 0.12
            c = V.direction_color(d)
            V.errorbars(ax, g["iso_year"], g["level_sa"], g["level_sa_ci_low"], g["level_sa_ci_high"], c,
                        f"{d} niveau désaisonnalisé (IC)", offset=off)
            ax.plot(g["iso_year"] + off, g["mean"], "o", mfc="none", color=c, ms=5, label=f"{d} moyenne brute")
            if "level_common_comparison" in g:
                ax.plot(g["iso_year"] + off, g["level_common_comparison"], "x", color=c, ms=5,
                        label=f"{d} semaines communes {min(cfg.comparison_years)}-{max(cfg.comparison_years)}")
        S.labels(ax, "Niveaux annuels des cercles", "année ISO", "k moyen (%)")
    ax = axes[0, 1]
    if seg is not None and len(seg):
        years = sorted(seg["iso_year"].unique())
        for i, d in enumerate(sorted(seg["direction"].unique())):
            data = [100 * seg[(seg["direction"] == d) & (seg["iso_year"] == y)]["rel_change"].to_numpy() for y in years]
            pos = np.arange(len(years)) + (-0.18 if i == 0 else 0.18)
            bp = ax.boxplot(data, positions=pos, widths=0.32, patch_artist=True, showfliers=True,
                            flierprops={"markersize": 2})
            for b in bp["boxes"]:
                b.set_facecolor(V.direction_color(d))
                b.set_alpha(0.55)
            ax.plot([], [], "s", color=V.direction_color(d), alpha=0.55, label=f"{d} tronçons")
        ax.axhline(0, color="#333333", lw=0.7)
        ax.set_xticks(np.arange(len(years)), [f"{y}/{y - 1}" for y in years], fontsize=7)
        n = seg.groupby("iso_year")["unit_id"].nunique()
        S.labels(ax, f"Évolution N/N-1 par tronçon (n ≈ {int(n.median())} par année)", "années comparées",
                 "évolution relative (%)")
    S.suptitle(fig, "Niveau structurel annuel : cercles et dispersion entre tronçons",
               f"{min(cfg.years)}-{max(cfg.years)} ; série {cfg.data.main_series} ; IC {int(cfg.uncertainty.ci_level * 100)} % "
               "bootstrap par blocs")
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "niveaux_annuels", "Gauche : niveau annuel des cercles PI et PE selon trois estimateurs (désaisonnalisé "
          "avec IC, moyenne brute, moyenne sur semaines communes). Droite : distribution entre tronçons de "
          "l'évolution relative annuelle du niveau désaisonnalisé.", legend_rows=3)


def _sensitivity(w, panel) -> None:
    cfg = panel.cfg
    rows = []
    variants = [(s, None, s) for s in [cfg.data.main_series] + list(cfg.data.sensitivity_series)]
    variants.append((cfg.data.main_series, cfg.years, f"{cfg.data.main_series} (profil {min(cfg.years)}-{max(cfg.years)})"))
    base = None
    for series, py, label in variants:
        for a in panel.approaches():
            df = panel.data(a, series)
            if np.isfinite(df["y"]).sum() == 0:
                continue
            _, lev, _ = P.normalized_frame(df, cfg, profile_years=py)
            lev = lev.assign(variant=label, approach=a)
            rows.append(lev)
    if not rows:
        return
    allv = pd.concat(rows, ignore_index=True)
    base = allv[allv["variant"] == cfg.data.main_series]
    out = []
    for (a, v), g in allv.groupby(["approach", "variant"]):
        m = g.merge(base[base["approach"] == a][["unit_id", "iso_year", "level_season_adjusted", "level_raw_mean"]],
                    on=["unit_id", "iso_year"], suffixes=("", "_ref"))
        for y, gy in m.groupby("iso_year"):
            out.append({"approach": a, "variante": v, "iso_year": y, "unites": len(gy),
                        "semaines_valides_med": gy["n_weeks"].median(),
                        "ecart_abs_moy_niveau_desais": (gy["level_season_adjusted"] - gy["level_season_adjusted_ref"]).abs().mean(),
                        "ecart_abs_moy_niveau_brut": (gy["level_raw_mean"] - gy["level_raw_mean_ref"]).abs().mean(),
                        "ecart_moy_niveau_desais": (gy["level_season_adjusted"] - gy["level_season_adjusted_ref"]).mean()})
    t = pd.DataFrame(out)
    t = t[t["variante"] != cfg.data.main_series]
    w.heading("Sensibilité des niveaux annuels aux semaines manquantes et reconstruites")
    w.p("Écart des niveaux annuels calculés avec d'autres séries (observations réelles seules) ou un autre profil "
        "de désaisonnalisation, par rapport à la série principale ; un écart faible indique que le niveau annuel "
        "n'est pas sensible à la reconstruction. " + " ; ".join(f"`{k}` : {v}" for k, v in SERIES_LABEL.items()) + ".")
    w.table(t, "Écarts de niveau annuel (points de k) entre variantes et série principale", "sensibilite_niveaux",
            index_columns=3, max_rows=50)
    w.csv(allv, "niveaux_annuels_variantes", "niveaux annuels par unité selon chaque variante de série et de profil")
    if len(t):
        w.find("level_sensitivity_max_ring", float(t[t["approach"] == "ring"]["ecart_abs_moy_niveau_desais"].max())
               if (t["approach"] == "ring").any() else None)
