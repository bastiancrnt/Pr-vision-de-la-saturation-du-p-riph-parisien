"""Bloc 2 — Saisonnalité annuelle : profils, normalisations, stabilité interannuelle, représentations lissées.

Question : existe-t-il une forme saisonnière annuelle stable, indépendante du niveau structurel de l'année ?
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.weekly_stats import profiles as P
from periph.weekly_stats import tools as T
from periph.weekly_stats import viz as V
from periph.weekly_stats.b1_structure import prepared


def build(w, panel) -> None:
    cfg = panel.cfg
    w.p("Profils hebdomadaires annuels par semaine ISO. Normalisation principale : "
        f"`{cfg.normalization.main}` (z = y / niveau désaisonnalisé de l'année) ; la normalisation additive "
        "(y - niveau) est comparée. Les corrélations interannuelles portent sur les semaines ISO communes aux deux "
        "années ; les effectifs sont indiqués. La semaine 53 (2020 seulement) n'a pas de semaine commune.")
    ctx = {a: w.safe(f"préparation ({a})", prepared, panel, a) for a in panel.approaches()}
    ring = ctx.get("ring")
    if ring is not None:
        z = _add_additive(ring[0])
        w.safe("Superposition des profils annuels", _superposition, w, panel, z)
        w.safe("Comparaison des normalisations", _normalizations, w, panel, z, ctx.get("segment"))
        w.safe("Corrélations interannuelles", _interyear, w, panel, z, ctx.get("segment"))
        w.safe("Distribution par semaine ISO", _by_week, w, panel, z)
        w.safe("Profils PI et PE", _pi_pe, w, panel, z)
        w.safe("Représentations lissées de la saisonnalité", _smoothers, w, panel, ctx)
    if ctx.get("segment") is not None:
        w.safe("Stabilité des profils entre tronçons", _between_segments, w, panel, ctx["segment"][0])
    w.methods([
        "Profil normalisé multiplicatif z = y / L_sa (L_sa : niveau désaisonnalisé, bloc 1) ; additif z = y - L_sa.",
        "Dispersion relative d'une normalisation = moyenne sur les semaines de l'écart-type interannuel de z, "
        "rapportée à l'amplitude du profil moyen (écart-type du profil moyen sur les semaines) : plus elle est "
        "faible, plus la forme annuelle est stable après normalisation.",
        "Élasticité amplitude / niveau : pente de log(écart-type intra-annuel de y) sur log(niveau annuel) entre "
        "tronçons-années (1 : amplitude proportionnelle au niveau, schéma multiplicatif ; 0 : schéma additif).",
        "Corrélations de Pearson et de Spearman entre profils de deux années sur les semaines ISO communes ; "
        "distances MAE et RMSE entre profils normalisés (unités de z ; équivalent en points de k = x niveau moyen).",
        "Lissages descriptifs : profil brut (moyenne par semaine ISO), moyennes mobiles centrées cycliques, noyau "
        "gaussien cyclique, séries de Fourier, splines cubiques cycliques (B-splines périodiques, moindres carrés).",
        "Ajustement descriptif : lissage ajusté sur toutes les années comparatives et comparé à ces mêmes données "
        "(en échantillon). Évaluation chronologique hors échantillon : pour chaque année cible T, lissage ajusté sur "
        "les années antérieures seulement (normalisation calculée sur ces seules années), comparé à la forme de T "
        "(y_T / moyenne de T sur ses semaines valides, profil renormalisé sur les mêmes semaines) : seule la forme "
        "est évaluée, le niveau de T étant supposé connu.",
        "Aucune méthode de lissage n'est sélectionnée : les écarts sont décrits, la « meilleure » variante est "
        "désignée a posteriori."])


def _add_additive(z: pd.DataFrame) -> pd.DataFrame:
    z = z.copy()
    z["z_add"] = z["y"] - z["L"]
    return z


# =========================================================================== superposition
def _superposition(w, panel, z) -> None:
    cfg = panel.cfg
    styles = V.year_styles(cfg.years, cfg.period.atypical_candidate_years)
    dirs = sorted(z["direction"].unique())
    fig, axes = S.figure(2, len(dirs), height=5.8, sharex=True)
    for j, d in enumerate(dirs):
        g = z[z["direction"] == d]
        for i, (col, ylab, title) in enumerate((("y", "k hebdomadaire (%)", "brut"),
                                                ("z", "k / niveau annuel", "normalisé (multiplicatif)"))):
            ax = axes[i, j]
            for y in cfg.years:
                gy = g[g["iso_year"] == y].sort_values("iso_week")
                if gy.empty:
                    continue
                st = styles[y]
                full = pd.Series(gy[col].to_numpy(), index=gy["iso_week"].to_numpy()).reindex(range(1, 54))
                ax.plot(full.index, full.to_numpy(), color=st["color"], ls=st["ls"], lw=st["lw"],
                        label=f"{y} ({int(gy[col].notna().sum())} sem.)" if i == 0 else None)
            if col == "z":
                ax.axhline(1, color="#888888", lw=0.6)
            V.week_axis(ax)
            S.labels(ax, f"Cercle {d} — {title}", "semaine ISO" if i == 1 else "", ylab)
    S.suptitle(fig, "Profils hebdomadaires annuels des cercles : bruts et normalisés",
               f"{min(cfg.years)}-{max(cfg.years)} ; années {', '.join(map(str, cfg.period.atypical_candidate_years))} "
               "en gris tirets ; trous = semaines non disponibles ; série " + cfg.data.main_series)
    S.legend_below(fig, axes, ncol=6)
    w.heading("Superposition des profils annuels")
    w.fig(fig, "profils_annuels_superposes", "Profils hebdomadaires de chaque année (haut : niveau brut ; bas : profil "
          "normalisé par le niveau désaisonnalisé de l'année). Les effectifs de semaines valides figurent dans la "
          "légende (cercle PI à gauche).", legend_rows=1)
    pv = z.pivot_table(index=["direction", "iso_week"], columns="iso_year", values="y").reset_index()
    w.csv(pv, "profils_bruts_cercles", "profil brut de chaque année par semaine ISO (cercles)")
    pz = z.pivot_table(index=["direction", "iso_week"], columns="iso_year", values="z").reset_index()
    w.csv(pz, "profils_normalises_cercles", "profil normalisé (multiplicatif) de chaque année par semaine ISO (cercles)")


# =========================================================================== normalisations
def _dispersion(g: pd.DataFrame, col: str, years: list[int]) -> tuple[float, float, int]:
    pv = g[g["iso_year"].isin(years)].pivot_table(index="iso_week", columns="iso_year", values=col)
    pv = pv[pv.notna().sum(axis=1) >= 2]
    if pv.empty:
        return np.nan, np.nan, 0
    sd = pv.std(axis=1).mean()
    amp = pv.mean(axis=1).std()
    return float(sd), float(sd / amp) if amp > 0 else np.nan, len(pv)


def _normalizations(w, panel, z, seg_ctx) -> None:
    cfg = panel.cfg
    rows = []
    for d, g in z.groupby("direction"):
        for pname, years in cfg.period_sets().items():
            for col, lab in (("y", "aucune (brut)"), ("z", "multiplicative"), ("z_add", "additive")):
                sd, rel, n = _dispersion(g, col, years)
                rows.append({"direction": d, "période": pname, "normalisation": lab, "semaines_comparées": n,
                             "ecart_type_interannuel_moyen": sd, "dispersion_relative": rel})
    t = pd.DataFrame(rows)
    w.heading("Normalisations additive et multiplicative")
    w.table(t, "Dispersion interannuelle des profils selon la normalisation (cercles) : écart-type interannuel "
            "moyen par semaine (unités de la normalisation) et dispersion relative à l'amplitude du profil",
            "comparaison_normalisations", index_columns=3)
    w.find("normalization_dispersion", {f"{r.direction}_{r.période}_{r.normalisation}": r.dispersion_relative
                                        for r in t.itertuples()})
    if seg_ctx is not None:
        zs = seg_ctx[0]
        ly = zs.groupby(["unit_id", "direction", "iso_year"])["y"].agg(["mean", "std", "count"]).reset_index()
        ly = ly[(ly["count"] >= cfg.data.min_weeks_per_year) & (ly["mean"] > 0) & (ly["std"] > 0)]
        out = []
        for d, g in ly.groupby("direction"):
            x, yv = np.log(g["mean"].to_numpy()), np.log(g["std"].to_numpy())
            pooled = T.ols_slope(x, yv)
            xc = x - g.groupby("unit_id")["mean"].transform(lambda s: np.log(s).mean()).to_numpy()
            yc = yv - g.groupby("unit_id")["std"].transform(lambda s: np.log(s).mean()).to_numpy()
            within = T.ols_slope(xc, yc)
            out.append({"direction": d, "troncons_annees": len(g), "elasticite_entre_troncons": pooled,
                        "elasticite_intra_troncon": within})
        e = pd.DataFrame(out)
        w.table(e, "Élasticité de l'amplitude saisonnière au niveau (tronçons-années ; 1 = multiplicatif, 0 = additif)",
                "elasticite_amplitude_niveau")
        w.find("amplitude_elasticity", {f"{r.direction}": {"entre": r.elasticite_entre_troncons,
                                        "intra": r.elasticite_intra_troncon} for r in e.itertuples()})


# =========================================================================== corrélations interannuelles
def _interyear_table(g: pd.DataFrame, col: str, years: list[int], scale: float) -> pd.DataFrame:
    pv = g.pivot_table(index="iso_week", columns="iso_year", values=col)
    rows = []
    for i, a in enumerate(years):
        for b in years[i + 1:]:
            if a not in pv.columns or b not in pv.columns:
                continue
            x, y = pv[a].to_numpy(), pv[b].to_numpy()
            rp, n = T.pair_corr(x, y, "pearson")
            rs, _ = T.pair_corr(x, y, "spearman")
            ok = np.isfinite(x) & np.isfinite(y)
            diff = (x - y)[ok]
            rows.append({"année_1": a, "année_2": b, "n_semaines_communes": n, "pearson": rp, "spearman": rs,
                         "mae": np.abs(diff).mean() if len(diff) else np.nan,
                         "rmse": np.sqrt((diff ** 2).mean()) if len(diff) else np.nan,
                         "mae_points_k": np.abs(diff).mean() * scale if len(diff) else np.nan})
    return pd.DataFrame(rows)


def _interyear(w, panel, z, seg_ctx) -> None:
    cfg = panel.cfg
    frames = []
    for d, g in z.groupby("direction"):
        scale = g["L"].mean()
        for col, lab in (("z", "normalisé multiplicatif"), ("z_add", "centré additif"), ("y", "brut")):
            t = _interyear_table(g, col, cfg.years, scale if col == "z" else 1.0)
            frames.append(t.assign(direction=d, profil=lab))
    t = pd.concat(frames, ignore_index=True)
    t = t[["direction", "profil"] + [c for c in t.columns if c not in ("direction", "profil")]]
    w.heading("Corrélations et distances interannuelles")
    main = t[t["profil"] == "normalisé multiplicatif"]
    w.table(main, "Corrélations et distances entre profils normalisés de deux années (cercles ; MAE en unités de z "
            "et en points de k équivalents)", "correlations_interannuelles", index_columns=4, max_rows=40)
    w.csv(t, "correlations_interannuelles_toutes_normalisations",
          "corrélations et distances interannuelles pour les profils bruts, centrés et normalisés")
    cmp_ = set(cfg.comparison_years)
    for d, g in main.groupby("direction"):
        both = g[g["année_1"].isin(cmp_) & g["année_2"].isin(cmp_)]
        w.find(f"interyear_corr_{d}", {"median_comparison": both["pearson"].median(),
                                       "median_all": g["pearson"].median(), "min_all": g["pearson"].min(),
                                       "median_spearman_comparison": both["spearman"].median()})
        atyp = g[g["année_1"].isin(cfg.period.atypical_candidate_years) | g["année_2"].isin(cfg.period.atypical_candidate_years)]
        w.find(f"interyear_corr_atypical_{d}", atyp["pearson"].median() if len(atyp) else None)
    # Figure : matrices de corrélation interannuelle (profils normalisés), effectifs annotés dans le CSV.
    dirs = sorted(main["direction"].unique())
    fig, axes = S.figure(1, len(dirs), height=3.4)
    for ax, d in zip(axes[0], dirs):
        g = main[main["direction"] == d]
        ys = cfg.years
        m = np.full((len(ys), len(ys)), np.nan)
        for r in g.itertuples():
            i, j = ys.index(r.année_1), ys.index(r.année_2)
            m[i, j] = m[j, i] = r.pearson
        np.fill_diagonal(m, 1.0)
        V.heatmap(ax, m, ys, ys, "corrélation de Pearson", diverging=True, vmax=1.0, annotate=True, fontsize=6.5)
        nmin = int(g["n_semaines_communes"].min()) if len(g) else 0
        S.labels(ax, f"Cercle {d} (≥ {nmin} semaines communes)", "année ISO", "année ISO")
    S.suptitle(fig, "Corrélations interannuelles des profils hebdomadaires normalisés",
               f"{min(cfg.years)}-{max(cfg.years)} ; semaines ISO communes à chaque paire ; Spearman et effectifs dans "
               "le tableau")
    w.fig(fig, "matrice_correlations_interannuelles", "Corrélation de Pearson entre les profils normalisés de chaque "
          "paire d'années, calculée sur les semaines ISO valides dans les deux années.")
    if seg_ctx is not None:
        zs = seg_ctx[0]
        rows = []
        for (u, d), g in zs.groupby(["unit_id", "direction"]):
            tt = _interyear_table(g, "z", cfg.comparison_years, 1.0)
            if len(tt):
                rows.append({"unit_id": u, "direction": d, "paires": len(tt), "pearson_median": tt["pearson"].median(),
                             "pearson_min": tt["pearson"].min(), "spearman_median": tt["spearman"].median(),
                             "semaines_communes_median": tt["n_semaines_communes"].median()})
        st = pd.DataFrame(rows)
        if len(st):
            w.csv(st, "correlations_interannuelles_troncons", "corrélations interannuelles des profils normalisés par "
                  "tronçon (années comparatives)")
            summ = st.groupby("direction")[["pearson_median", "pearson_min"]].describe(
                percentiles=[0.1, 0.5, 0.9]).round(4)
            summ.columns = [f"{a}_{b}" for a, b in summ.columns]
            w.table(summ.reset_index(), "Distribution entre tronçons de la corrélation interannuelle (médiane et "
                    "minimum des paires d'années comparatives) des profils normalisés", index_columns=1)
            w.find("segment_interyear_corr_median", {d: float(g["pearson_median"].median())
                                                     for d, g in st.groupby("direction")})


# =========================================================================== par semaine ISO
def _week_stats(g: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    rows = []
    for wk, gw in g[g["iso_year"].isin(years)].groupby("iso_week"):
        d = T.describe(gw["z"], (0.25, 0.5, 0.75))
        rows.append({"iso_week": wk, "annees": d["n"], "moyenne": d.get("mean"), "mediane": d.get("median"),
                     "ecart_type": d.get("std"), "min": d.get("min"), "max": d.get("max"), "q25": d.get("q25"),
                     "q75": d.get("q75"), "cv": d.get("std") / d.get("mean") if d.get("mean") else np.nan,
                     "moyenne_brute": gw["y"].mean()})
    return pd.DataFrame(rows)


def _by_week(w, panel, z) -> None:
    cfg = panel.cfg
    cal = panel.weeks[panel.weeks["iso_year"].isin(cfg.years)]
    lab = cal.groupby("iso_week").agg(categorie_frequente=("vacation_week_category", lambda s: s.mode().iloc[0]),
                                      type_frequent=("vacation_type", lambda s: s.mode().iloc[0]),
                                      feries=("holiday_names", lambda s: " | ".join(sorted({x for x in s if x}))))
    frames = []
    for d, g in z.groupby("direction"):
        for pname, years in cfg.period_sets().items():
            frames.append(_week_stats(g, years).assign(direction=d, période=pname))
    t = pd.concat(frames, ignore_index=True).merge(lab.reset_index(), on="iso_week", how="left")
    t = t[["direction", "période"] + [c for c in t.columns if c not in ("direction", "période")]]
    w.heading("Distribution des valeurs normalisées par semaine ISO")
    w.csv(t, "statistiques_par_semaine_iso", "moyenne, médiane, dispersion et quantiles de z par semaine ISO, "
          "par cercle et par période")
    n = cfg.seasonality.stable_top_n
    pc = f"{min(cfg.comparison_years)}-{max(cfg.comparison_years)}"
    sub = t[(t["période"] == pc) & (t["annees"] >= 3)]
    stab = sub.sort_values("ecart_type").groupby("direction").head(n)
    var = sub.sort_values("ecart_type", ascending=False).groupby("direction").head(n)
    cols = ["direction", "iso_week", "annees", "moyenne", "ecart_type", "min", "max", "categorie_frequente",
            "type_frequent", "feries"]
    w.table(stab[cols], f"Semaines ISO les plus stables entre années (plus faible écart-type de z, {pc}, au moins "
            "3 années)", "semaines_stables", index_columns=2)
    w.table(var[cols], f"Semaines ISO les plus variables entre années (plus fort écart-type de z, {pc})",
            "semaines_variables", index_columns=2)
    w.find("stable_weeks", {d: g["iso_week"].astype(int).tolist() for d, g in stab.groupby("direction")})
    w.find("variable_weeks", {d: g["iso_week"].astype(int).tolist() for d, g in var.groupby("direction")})
    w.find("variable_weeks_categories", {d: g["categorie_frequente"].value_counts().to_dict()
                                         for d, g in var.groupby("direction")})
    # Figure : profil moyen et dispersion interannuelle.
    dirs = sorted(t["direction"].unique())
    pa = f"{min(cfg.years)}-{max(cfg.years)}"
    fig, axes = S.figure(len(dirs), 1, height=2.5 * len(dirs) + 0.9, sharex=True)
    for ax, d in zip(axes[:, 0], dirs):
        g = t[(t["direction"] == d) & (t["période"] == pc)].sort_values("iso_week")
        c = V.direction_color(d)
        ax.fill_between(g["iso_week"], g["min"], g["max"], color=c, alpha=0.15, lw=0, label=f"min-max {pc}")
        ax.fill_between(g["iso_week"], g["q25"], g["q75"], color=c, alpha=0.35, lw=0, label=f"quartiles {pc}")
        ax.plot(g["iso_week"], g["mediane"], color=c, lw=1.5, label=f"médiane {pc}")
        ga = t[(t["direction"] == d) & (t["période"] == pa)].sort_values("iso_week")
        ax.plot(ga["iso_week"], ga["mediane"], color="#333333", lw=0.9, ls="--", label=f"médiane {pa}")
        ax.axhline(1, color="#888888", lw=0.6)
        V.week_axis(ax)
        S.labels(ax, f"Cercle {d}", "semaine ISO", "k / niveau annuel")
    S.suptitle(fig, "Profil saisonnier normalisé moyen et dispersion interannuelle",
               f"profil multiplicatif ; bandes calculées sur {pc} ; effectifs d'années par semaine dans le CSV")
    S.legend_below(fig, axes, ncol=4)
    w.fig(fig, "profil_saisonnier_dispersion", "Médiane, quartiles et extrêmes interannuels du profil normalisé par "
          "semaine ISO (années comparatives), et médiane sur toutes les années.", legend_rows=1)


def _pi_pe(w, panel, z) -> None:
    cfg = panel.cfg
    if not {"PI", "PE"} <= set(z["direction"]):
        return
    rows = []
    for pname, years in cfg.period_sets().items():
        g = z[z["iso_year"].isin(years)]
        prof = g.groupby(["direction", "iso_week"])["z"].mean().unstack(0)
        r, n = T.pair_corr(prof["PI"], prof["PE"])
        rs, _ = T.pair_corr(prof["PI"], prof["PE"], "spearman")
        rows.append({"période": pname, "annee": "profil moyen", "n_semaines": n, "pearson": r, "spearman": rs,
                     "mae_z": (prof["PI"] - prof["PE"]).abs().mean()})
    for y in cfg.years:
        g = z[z["iso_year"] == y].pivot_table(index="iso_week", columns="direction", values="z")
        if {"PI", "PE"} <= set(g.columns):
            r, n = T.pair_corr(g["PI"], g["PE"])
            rs, _ = T.pair_corr(g["PI"], g["PE"], "spearman")
            rows.append({"période": str(y), "annee": str(y), "n_semaines": n, "pearson": r, "spearman": rs,
                         "mae_z": (g["PI"] - g["PE"]).abs().mean()})
    t = pd.DataFrame(rows)
    w.heading("Comparaison des profils saisonniers PI et PE")
    w.table(t, "Similarité des profils normalisés PI et PE (profil moyen par période, puis année par année)",
            "profils_PI_PE")
    w.find("pi_pe_profile_corr", {r.période: r.pearson for r in t.itertuples()})


# =========================================================================== lissages
def _windows(t: pd.DataFrame, hist_prof: np.ndarray) -> dict[str, np.ndarray]:
    """Fenêtres d'évaluation (calendrier de la semaine cible ; variations rapides et forte circulation : profil
    historique seul, aucune information de l'année cible)."""
    wk = t["iso_week"].clip(upper=52).to_numpy() - 1
    diff = np.abs(np.diff(np.r_[hist_prof[-1], hist_prof]))
    rapid_thr = np.nanquantile(diff, 0.75) if np.isfinite(diff).any() else np.inf
    high_thr = np.nanquantile(hist_prof, 0.75) if np.isfinite(hist_prof).any() else np.inf
    cat = t["vacation_week_category"].astype(str).to_numpy()
    typ = t["vacation_type"].astype(str).to_numpy()
    return {"toutes": np.ones(len(t), bool),
            "vacances d'été": (typ == "ete") & np.isin(cat, ["vacances_debut", "vacances", "vacances_fin"]),
            "rentrée de septembre": (typ == "ete") & (cat == "rentree"),
            "période de Noël": (typ == "noel") & np.isin(cat, ["pre_vacances", "vacances_debut", "vacances",
                                                               "vacances_fin", "rentree"]),
            "variations rapides": diff[wk] >= rapid_thr,
            "forte circulation": hist_prof[wk] >= high_thr}


def _oos_unit(g: pd.DataFrame, cfg, names: list[str]) -> list[dict]:
    """Évaluation chronologique des lissages pour une unité (données y, iso_year, iso_week, year_fraction...)."""
    rows = []
    s = cfg.seasonality
    g = P.base(g)
    start = s.oos_history_start or min(cfg.years)
    for T_ in s.oos_target_years:
        hist_years = [y for y in cfg.years if start <= y < T_]
        h = g[g["iso_year"].isin(hist_years) & np.isfinite(g["y"])]
        t = g[(g["iso_year"] == T_) & np.isfinite(g["y"])]
        if len(hist_years) < 1 or len(h) < 26 or len(t) < 13:
            continue
        prof = P.seasonal_profile(h, hist_years, cfg.normalization.profile_iterations)
        hh = h.merge(prof, on=["unit_id", "iso_week"], how="left")
        lev = (hh["y"] / hh["S"]).groupby(hh["iso_year"]).transform("mean")
        hh["z"] = hh["y"] / lev
        level_T = t["y"].mean()
        actual = t["y"].to_numpy() / level_T
        hist_raw = P.week_profile(hh, "z")
        wins = _windows(t, hist_raw)
        for name in names:
            pred = P.fit_smoother(name, hh, s.spline_ridge)(t)
            if not np.isfinite(pred).any():
                continue
            pred = pred / np.nanmean(pred)                       # même base que la forme cible
            err = pred - actual
            for wn, m in wins.items():
                e = err[m & np.isfinite(err)]
                if len(e):
                    rows.append({"target_year": T_, "historique": f"{min(hist_years)}-{max(hist_years)}",
                                 "lissage": name, "fenêtre": wn, "n": len(e), "mae_z": np.abs(e).mean(),
                                 "rmse_z": np.sqrt((e ** 2).mean()), "biais_z": e.mean(),
                                 "mae_points_k": np.abs(e).mean() * level_T})
    return rows


def _smoothers(w, panel, ctx) -> None:
    cfg = panel.cfg
    s = cfg.seasonality
    names = P.smoother_names(cfg)
    z = ctx["ring"][0]
    # ---------------- ajustement descriptif (en échantillon) sur les années comparatives
    rows, fits = [], {}
    for d, g in z.groupby("direction"):
        h = g[g["iso_year"].isin(cfg.comparison_years) & np.isfinite(g["z"])]
        raw = P.week_profile(h, "z")
        grid = pd.DataFrame({"iso_week": np.arange(1, 53), "year_fraction": (np.arange(1, 53) - 0.5) / 52})
        for name in names:
            f = P.fit_smoother(name, h, s.spline_ridge)
            pts = f(h)
            curve = f(grid)
            fits[(d, name)] = curve
            e = pts - h["z"].to_numpy()
            rows.append({"direction": d, "lissage": name, "n_points": len(h), "rmse_points": np.sqrt(np.nanmean(e ** 2)),
                         "rmse_vs_profil_brut": np.sqrt(np.nanmean((curve - raw) ** 2)),
                         "ecart_max_vs_profil_brut": np.nanmax(np.abs(curve - raw)),
                         "rugosite": np.nanmean(np.abs(np.diff(np.r_[curve[-1], curve, curve[0]], 2)))})
    desc = pd.DataFrame(rows)
    w.heading("Représentations lissées de la saisonnalité")
    w.p("Ajustement descriptif en échantillon (années comparatives) : écart aux points hebdomadaires, au profil brut "
        "moyen (capacité à suivre les formes observées), et rugosité (moyenne des différences secondes absolues). "
        "Un lissage très proche du profil brut reproduit aussi son bruit d'échantillonnage.")
    w.table(desc, "Ajustement descriptif des lissages au profil normalisé des cercles (unités de z)",
            "lissages_ajustement_descriptif", index_columns=2, max_rows=40)
    # ---------------- hors échantillon chronologique
    oos = []
    for d, g in z.groupby("direction"):
        oos += [dict(r, approach="ring", unit_id=d, direction=d) for r in _oos_unit(g, cfg, names)]
    if s.segment_level and ctx.get("segment") is not None:
        zs = ctx["segment"][0]
        for (u, d), g in zs.groupby(["unit_id", "direction"]):
            oos += [dict(r, approach="segment", unit_id=u, direction=d) for r in _oos_unit(g, cfg, names)]
    o = pd.DataFrame(oos)
    if o.empty:
        w.unavailable("évaluation hors échantillon des lissages", "historique insuffisant pour les années cibles")
        return
    w.csv(o, "lissages_hors_echantillon_detail", "erreurs hors échantillon des lissages par unité, année cible et fenêtre")
    agg = o.groupby(["approach", "direction", "lissage", "fenêtre"]).apply(
        lambda g: pd.Series({"unites": g["unit_id"].nunique(), "annees_cibles": g["target_year"].nunique(),
                             "n": g["n"].sum(), "mae_z": np.average(g["mae_z"], weights=g["n"]),
                             "rmse_z": np.sqrt(np.average(g["rmse_z"] ** 2, weights=g["n"])),
                             "mae_points_k": np.average(g["mae_points_k"], weights=g["n"])}),
        include_groups=False).reset_index()
    w.csv(agg, "lissages_hors_echantillon", "erreurs hors échantillon des lissages par approche, sens et fenêtre")
    allw = agg[agg["fenêtre"] == "toutes"]
    piv = allw.pivot_table(index="lissage", columns=["approach", "direction"], values="rmse_z").reindex(names)
    piv.columns = [f"rmse_z {a} {d}" for a, d in piv.columns]
    w.table(piv.reset_index(), "Erreur quadratique hors échantillon de la forme saisonnière (unités de z) par lissage "
            f"(années cibles {', '.join(map(str, s.oos_target_years))}, historique à partir de "
            f"{s.oos_history_start or min(cfg.years)}) ; meilleure valeur désignée a posteriori", "lissages_rmse_hors_echantillon")
    win = agg[(agg["approach"] == "ring")].pivot_table(index=["direction", "lissage"], columns="fenêtre",
                                                        values="mae_z").reset_index()
    w.table(win, "MAE hors échantillon de la forme (unités de z) par fenêtre calendaire, cercles", "lissages_par_fenetre",
            index_columns=2, max_rows=40)
    best = allw.sort_values("rmse_z").groupby(["approach", "direction"]).head(1)
    w.find("smoother_best_oos", {f"{r.approach}_{r.direction}": {"lissage": r.lissage, "rmse_z": r.rmse_z}
                                 for r in best.itertuples()})
    raw_r = allw[allw["lissage"] == "raw"].set_index(["approach", "direction"])["rmse_z"]
    w.find("smoother_raw_oos", {f"{a}_{d}": v for (a, d), v in raw_r.items()})
    # ---------------- figure
    dirs = sorted(z["direction"].unique())
    plot_names = [n for n in s.plot_smoothers if n in names]
    fig, axes = S.figure(len(dirs), 2, height=2.7 * len(dirs) + 0.9, gridspec_kw={"width_ratios": [2.2, 1]})
    cols = dict(zip(plot_names, V.SMOOTHER))
    for i, d in enumerate(dirs):
        ax = axes[i, 0]
        h = z[(z["direction"] == d) & z["iso_year"].isin(cfg.comparison_years)]
        ax.scatter(h["iso_week"], h["z"], s=4, color="#b5b5b5", label="semaines (années comparatives)")
        for n_ in plot_names:
            ax.plot(np.arange(1, 53), fits[(d, n_)], color=cols[n_], lw=1.1, label=n_)
        V.week_axis(ax)
        S.labels(ax, f"Cercle {d} — ajustement descriptif", "semaine ISO", "k / niveau annuel")
        ax = axes[i, 1]
        sub = allw[allw["direction"] == d]
        for k, (ap, mk) in enumerate((("ring", "o"), ("segment", "s"))):
            g = sub[sub["approach"] == ap].set_index("lissage").reindex(names)
            if g["rmse_z"].notna().any():
                ax.plot(g["rmse_z"], np.arange(len(names)), mk, color=V.direction_color(d) if ap == "ring" else "#555555",
                        ms=4, label="cercle" if ap == "ring" else "tronçons (agrégés)")
        ax.set_yticks(np.arange(len(names)), names, fontsize=6.3)
        ax.invert_yaxis()
        S.labels(ax, "Hors échantillon", "RMSE de la forme (z)", "")
    S.suptitle(fig, "Représentations de la saisonnalité : ajustement descriptif et précision hors échantillon",
               f"gauche : années {min(cfg.comparison_years)}-{max(cfg.comparison_years)} ; droite : années cibles "
               f"{', '.join(map(str, s.oos_target_years))}, forme seule (niveau supposé connu)")
    S.legend_below(fig, axes, ncol=4)
    w.fig(fig, "comparaison_lissages", "Gauche : profil normalisé des semaines et lissages principaux ajustés sur les "
          "années comparatives. Droite : RMSE hors échantillon de la forme saisonnière pour tous les lissages "
          "(cercle et moyenne pondérée des tronçons).", legend_rows=2)


# =========================================================================== tronçons
def _between_segments(w, panel, zs) -> None:
    cfg = panel.cfg
    g = zs[zs["iso_year"].isin(cfg.comparison_years)]
    prof = g.groupby(["unit_id", "direction", "iso_week"])["z"].mean().reset_index()
    rows = []
    for d, gd in prof.groupby("direction"):
        pv = gd.pivot(index="iso_week", columns="unit_id", values="z")
        ring = pv.mean(axis=1)
        for u in pv.columns:
            r, n = T.pair_corr(pv[u], ring)
            loo = pv.drop(columns=u).mean(axis=1)
            r_loo, _ = T.pair_corr(pv[u], loo)
            rows.append({"unit_id": u, "direction": d, "n_semaines": n, "corr_profil_cercle": r,
                         "corr_profil_autres_troncons": r_loo, "mae_vs_autres": (pv[u] - loo).abs().mean(),
                         "amplitude_profil": pv[u].std()})
    t = pd.DataFrame(rows)
    w.heading("Stabilité des profils saisonniers entre tronçons")
    w.csv(t, "profils_troncons_vs_cercle", "corrélation du profil normalisé moyen de chaque tronçon avec celui des "
          "autres tronçons du même sens")
    s = t.groupby("direction")[["corr_profil_autres_troncons", "mae_vs_autres", "amplitude_profil"]].describe(
        percentiles=[0.1, 0.5, 0.9])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    w.table(s.reset_index(), f"Distribution entre tronçons de la similarité de leur profil normalisé moyen "
            f"({min(cfg.comparison_years)}-{max(cfg.comparison_years)}) avec la moyenne des autres tronçons du sens",
            index_columns=1)
    w.find("segment_profile_corr", {d: {"median": float(g["corr_profil_autres_troncons"].median()),
                                        "q10": float(g["corr_profil_autres_troncons"].quantile(0.1))}
                                    for d, g in t.groupby("direction")})
