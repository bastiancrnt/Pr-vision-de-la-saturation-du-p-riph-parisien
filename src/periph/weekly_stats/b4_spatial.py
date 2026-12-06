"""Bloc 4 — Structure spatiale à la maille hebdomadaire (PI / PE, tronçons, corrélations, regroupements).

Question : conserver des modèles indépendants par tronçon, ou mutualiser l'apprentissage ?

Transformations comparées (une valeur par unité-semaine) :
- brut : y ; normalisé : z = y / L (niveau annuel désaisonnalisé) ; sans niveau annuel : y - L ;
- sans saisonnalité (résidu) : r = y / (L x S) - 1, S = profil saisonnier de l'unité (années de référence).
Corrélations sur les semaines communes valides de chaque paire (effectifs conservés), jamais de remplacement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.weekly_stats import tools as T
from periph.weekly_stats import viz as V
from periph.weekly_stats.b1_structure import prepared
from periph.weekly_stats.data import topological_distance

TRANSFO = {"y": "brut", "z": "normalisé", "y_minus_L": "sans niveau annuel", "r": "sans saisonnalité (résidu)"}
CLUSTER_COLORS = ["#1f5fbf", "#e8731a", "#1a9e5c", "#c92a2a", "#6741d9", "#8f5a00", "#0b7285", "#a61e4d"]


def transformed(panel, approach: str) -> pd.DataFrame:
    z, _, _ = prepared(panel, approach)
    z = z[np.isfinite(z["y"])].copy()
    z["y_minus_L"] = z["y"] - z["L"]
    z["r"] = z["y"] / (z["L"] * z["S"]) - 1
    z["block"] = T.week_blocks(z["week_start"], panel.cfg.uncertainty.block_weeks)
    return z


def build(w, panel) -> None:
    cfg = panel.cfg
    w.p("Les corrélations hebdomadaires sont calculées sur quatre transformations, du niveau brut (dominé par la "
        "saisonnalité commune et les années atypiques) au résidu sans niveau ni saisonnalité (co-variations propres). "
        "Les tronçons observés une même semaine ne sont pas des observations indépendantes : les IC utilisent des "
        "blocs de semaines.")
    d = {a: w.safe(f"transformations ({a})", transformed, panel, a) for a in panel.approaches()}
    if d.get("ring") is not None:
        w.safe("Comparaison PI / PE", _pi_pe, w, panel, d["ring"])
    if d.get("segment") is not None:
        seg = d["segment"]
        metrics = w.safe("Indicateurs par tronçon", _segment_metrics, w, panel, seg, d.get("ring"))
        w.safe("Matrices de corrélation entre tronçons", _correlations, w, panel, seg)
        if cfg.clustering.enabled and metrics is not None:
            w.safe("Regroupement exploratoire des tronçons", _clustering, w, panel, seg, metrics)
    w.methods([
        "Corrélations de Pearson et de Spearman par paire, sur les semaines valides communes (au moins "
        f"{cfg.spatial.min_common_weeks} semaines sur la période, {cfg.spatial.per_year_min_common_weeks} par année).",
        "Distance topologique : nombre de tronçons entre deux tronçons d'un même anneau (ordre physique D10, "
        f"distance cyclique) ; voisins : distance <= {cfg.spatial.neighbour_max_distance} ; éloignés : >= "
        f"{cfg.spatial.far_min_distance}.",
        "Variabilité hebdomadaire : écart-type intra-annuel de z ; interannuelle : coefficient de variation des niveaux "
        "annuels désaisonnalisés ; résiduelle : écart-type de r.",
        "Sensibilités calendaires d'un tronçon : moyenne de r sur les semaines concernées moins moyenne de r sur les "
        "semaines ordinaires.",
        f"Repérage des tronçons particuliers : déciles extrêmes (quantile {cfg.spatial.flag_quantile}) de chaque "
        "indicateur, seuils relatifs à la distribution observée (aucun seuil absolu imposé).",
        "Classification exploratoire : hiérarchique ascendante, lien moyen, k de "
        f"{cfg.clustering.k_min} à {cfg.clustering.k_max} ; qualité : silhouette ; stabilité : indice de Rand ajusté "
        f"moyen sur {cfg.clustering.n_boot} rééchantillonnages (blocs de semaines ou sous-échantillons de tronçons). "
        "Aucun nombre de groupes n'est retenu."])


# =========================================================================== PI / PE
def _pi_pe(w, panel, z) -> None:
    cfg = panel.cfg
    if not {"PI", "PE"} <= set(z["direction"]):
        w.unavailable("comparaison PI / PE", "un des deux cercles est absent")
        return
    rows = []
    year_of = z.drop_duplicates("week_start").set_index("week_start")["iso_year"]
    for col, lab in TRANSFO.items():
        pv = z.pivot_table(index="week_start", columns="direction", values=col)
        yrs = year_of.reindex(pv.index).to_numpy()
        for period, years in [("toutes", cfg.years)] + [(str(y), [y]) for y in cfg.years]:
            sub = pv[np.isin(yrs, years)]
            rp, n = T.pair_corr(sub["PI"], sub["PE"], "pearson")
            rs, _ = T.pair_corr(sub["PI"], sub["PE"], "spearman")
            rows.append({"transformation": lab, "période": period, "n_semaines": n, "pearson": rp, "spearman": rs})
    t = pd.DataFrame(rows)
    w.heading("Comparaison des cercles PI et PE")
    w.table(t[t["période"] == "toutes"], "Corrélations PI / PE des niveaux hebdomadaires selon la transformation "
            f"({min(cfg.years)}-{max(cfg.years)})", "correlations_PI_PE", index_columns=2)
    w.csv(t, "correlations_PI_PE_par_annee", "corrélations PI / PE par transformation et par année")
    w.find("pi_pe_corr", {r.transformation: r.pearson for r in t[t["période"] == "toutes"].itertuples()})
    pv = z.pivot_table(index=["week_start", "iso_year"], columns="direction", values="y").dropna().reset_index()
    pv["diff"] = pv["PE"] - pv["PI"]
    pv["rel"] = pv["PE"] / pv["PI"] - 1
    d = []
    for y, g in pv.groupby("iso_year"):
        for col in ("diff", "rel"):
            ds = T.describe(g[col], (0.1, 0.25, 0.5, 0.75, 0.9))
            d.append({"iso_year": y, "mesure": "PE - PI (points)" if col == "diff" else "PE / PI - 1", **ds})
    dd = pd.DataFrame(d)
    w.table(dd[["iso_year", "mesure", "n", "mean", "median", "std", "q10", "q25", "q75", "q90"]],
            "Différences hebdomadaires absolues et relatives entre cercles, par année (semaines communes)",
            "differences_PI_PE", index_columns=2)
    rel = dd[dd["mesure"] == "PE / PI - 1"]
    w.find("pe_pi_rel_diff_by_year", dict(zip(rel["iso_year"].astype(str), rel["mean"])))
    # Sensibilités calendaires comparées (résidu r, mêmes semaines).
    rv = z.pivot_table(index="week_start", columns="direction", values="r")
    cal = panel.weeks.set_index("week_start").reindex(rv.index)
    blocks = T.week_blocks(rv.index, cfg.uncertainty.block_weeks)
    flag = lambda c: cal[c].fillna(False).astype(bool)  # noqa: E731
    feats = {"semaine de vacances": flag("is_vacation_week"), "pré-vacances": cal["vacation_week_category"]
             .astype(str).eq("pre_vacances"), "rentrée": cal["vacation_week_category"].astype(str).eq("rentree"),
             "férié en semaine": flag("has_holiday_weekday"), "pont": flag("has_bridge")}
    ordin = flag("ordinary").to_numpy()
    u = cfg.uncertainty
    rows = []
    for lab, m in feats.items():
        m = m.to_numpy()
        row = {"caractéristique": lab, "semaines": int(m.sum())}
        for dname in ("PI", "PE"):
            v = rv[dname].to_numpy()
            row[f"effet_{dname}"] = np.nanmean(v[m]) - np.nanmean(v[ordin])
        both = m & np.isfinite(rv["PI"].to_numpy()) & np.isfinite(rv["PE"].to_numpy())
        diff = (rv["PE"] - rv["PI"]).to_numpy()[both]
        lo, hi, p = T.cluster_bootstrap(diff, blocks[both], "mean", u.n_boot, u.seed, u.ci_level)
        row.update({"ecart_PE_moins_PI": diff.mean() if len(diff) else np.nan, "ic_bas": lo, "ic_haut": hi, "p_boot": p})
        rows.append(row)
    s = pd.DataFrame(rows)
    s["q_bh"] = T.bh_fdr(s["p_boot"].to_numpy())
    w.table(s, "Sensibilité calendaire comparée des cercles : effet sur le résidu r (écart aux semaines ordinaires) et "
            "écart apparié PE - PI sur les mêmes semaines", "sensibilite_calendaire_PI_PE",
            formats={c: "pct" for c in ("effet_PI", "effet_PE", "ecart_PE_moins_PI", "ic_bas", "ic_haut")})
    # Figure PI / PE
    plt = S.plt()
    fig = plt.figure(figsize=(S.FULL_WIDTH, 5.8))
    axd = fig.subplot_mosaic([["t", "t"], ["a", "b"]])
    styles = V.year_styles(cfg.years, cfg.period.atypical_candidate_years)
    ax = axd["t"]
    rr = pv.set_index("week_start")["rel"]
    reg = T.regular_series(rr.index, rr.to_numpy())
    ax.plot(reg.index, 100 * reg.to_numpy(), color="#333333", lw=0.9, label="PE / PI - 1 (hebdomadaire)")
    ax.axhline(0, color="#888888", lw=0.6)
    S.labels(ax, "Écart relatif hebdomadaire entre cercles", "semaine (lundi)", "PE / PI - 1 (%)")
    ax = axd["a"]
    for y, g in pv.groupby("iso_year"):
        st = styles.get(y, {"color": "#555555"})
        ax.scatter(g["PI"], g["PE"], s=6, color=st["color"], label=str(y))
    lo_, hi_ = np.nanmin(pv[["PI", "PE"]].to_numpy()), np.nanmax(pv[["PI", "PE"]].to_numpy())
    ax.plot([lo_, hi_], [lo_, hi_], color="#c92a2a", lw=0.8)
    S.labels(ax, f"Niveaux bruts (n = {len(pv)} semaines)", "k PI (%)", "k PE (%)")
    ax = axd["b"]
    zc = z[z["iso_year"].isin(cfg.comparison_years)]
    prof = zc.groupby(["direction", "iso_week"])["z"].mean().unstack(0)
    for dname in ("PI", "PE"):
        ax.plot(prof.index, prof[dname], color=V.direction_color(dname), lw=1.3, label=f"profil normalisé {dname}")
    V.week_axis(ax)
    S.labels(ax, f"Profils normalisés {min(cfg.comparison_years)}-{max(cfg.comparison_years)}", "semaine ISO",
             "k / niveau annuel")
    S.suptitle(fig, "Cercles intérieur (PI) et extérieur (PE) : niveaux, écarts et profils",
               f"{min(cfg.years)}-{max(cfg.years)} ; semaines valides dans les deux cercles ; série {cfg.data.main_series}")
    S.legend_below(fig, list(axd.values()), ncol=6)
    w.fig(fig, "comparaison_PI_PE", "Haut : écart relatif hebdomadaire PE / PI. Bas gauche : niveaux hebdomadaires "
          "PE en fonction de PI, par année (diagonale : égalité). Bas droite : profils normalisés moyens.", legend_rows=2)


# =========================================================================== tronçons
def _segment_metrics(w, panel, z, ring) -> pd.DataFrame:
    cfg = panel.cfg
    f = panel.frame[(panel.frame["approach"] == "segment") & panel.frame["in_scope"]]
    cov = f.groupby("unit_id").agg(semaines=("week_start", "size"), part_exploitable=("used", "mean"),
                                   part_reconstruite=("reconstructed_used", "mean"),
                                   part_cellules_reconstruites=("reconstructed_cell_share", "mean"))
    ring_r = ring.pivot_table(index="week_start", columns="direction", values="r") if ring is not None else None
    zc = z[z["iso_year"].isin(cfg.comparison_years)]
    ring_prof = zc.groupby(["direction", "iso_week"])["z"].mean()
    half = len(cfg.comparison_years) // 2
    early, late = cfg.comparison_years[:half], cfg.comparison_years[half:]
    lev = z.groupby(["unit_id", "iso_year"])["L"].first().unstack()
    ring_lev = ring.groupby(["direction", "iso_year"])["L"].first().unstack() if ring is not None else None
    rows = []
    for (u, d), g in z.groupby(["unit_id", "direction"]):
        gc = g[g["iso_year"].isin(cfg.comparison_years)]
        prof = gc.groupby("iso_week")["z"].mean()
        rp, _ = T.pair_corr(prof, ring_prof.loc[d].reindex(prof.index)) if d in ring_prof.index.get_level_values(0) \
            else (np.nan, 0)
        pe = g[g["iso_year"].isin(early)].groupby("iso_week")["z"].mean()
        pl = g[g["iso_year"].isin(late)].groupby("iso_week")["z"].mean()
        stab, _ = T.pair_corr(pe.reindex(range(1, 54)), pl.reindex(range(1, 54)))
        rr = np.nan
        if ring_r is not None and d in ring_r:
            rr, _ = T.pair_corr(g.set_index("week_start")["r"], ring_r[d].reindex(g["week_start"]).to_numpy())
        lv = lev.loc[u].dropna() if u in lev.index else pd.Series(dtype=float)
        ch = (lv / lv.shift(1) - 1).dropna()
        spec = np.nan
        if ring_lev is not None and d in ring_lev.index and len(ch):
            rch = (ring_lev.loc[d] / ring_lev.loc[d].shift(1) - 1).reindex(ch.index)
            spec = float((ch - rch).abs().mean())
        o = g["ordinary"].astype(bool)
        base_r = g.loc[o, "r"].mean()
        sens = {}
        for lab, m in {"sens_vacances_ete": (g["vacation_type"].astype(str) == "ete") & g["is_vacation_week"].astype(bool),
                       "sens_noel": (g["vacation_type"].astype(str) == "noel") & g["is_vacation_week"].astype(bool),
                       "sens_ferie_semaine": g["has_holiday_weekday"].astype(bool),
                       "sens_pont": g["has_bridge"].astype(bool), "sens_rentree": g["vacation_week_category"]
                       .astype(str).eq("rentree")}.items():
            sens[lab] = g.loc[m, "r"].mean() - base_r if m.any() else np.nan
        rows.append({"unit_id": u, "direction": d, "niveau_moyen": g["y"].mean(),
                     "variabilite_hebdo": g.groupby("iso_year")["z"].std().mean(),
                     "variabilite_interannuelle": lv.std() / lv.mean() if len(lv) > 1 else np.nan,
                     "variabilite_residuelle": g["r"].std(), "amplitude_profil": prof.std(),
                     "corr_profil_cercle": rp, "corr_residu_cercle": rr, "stabilite_profil": stab,
                     "pente_niveau_rel_par_an": T.ols_slope(lv.index.to_numpy("float64"), lv.to_numpy()) / lv.mean()
                     if len(lv) > 2 else np.nan, "evolution_specifique": spec, **sens})
    m = pd.DataFrame(rows).merge(cov.reset_index(), on="unit_id", how="left")
    m = m.merge(panel.topo[["unit_id", "position", "libelle"]] if "libelle" in panel.topo else
                panel.topo[["unit_id", "position"]], on="unit_id", how="left")
    q = cfg.spatial.flag_quantile
    flags = []
    for _, g in m.groupby("direction"):
        f_ = pd.DataFrame(index=g.index)
        f_["tres_proche_du_cercle"] = (g["corr_profil_cercle"] >= g["corr_profil_cercle"].quantile(1 - q)) & \
            (g["corr_residu_cercle"] >= g["corr_residu_cercle"].median())
        f_["saisonnalite_particuliere"] = g["corr_profil_cercle"] <= g["corr_profil_cercle"].quantile(q)
        f_["evolution_specifique"] = g["evolution_specifique"] >= g["evolution_specifique"].quantile(1 - q)
        f_["forte_variabilite_residuelle"] = g["variabilite_residuelle"] >= g["variabilite_residuelle"].quantile(1 - q)
        flags.append(f_)
    fl = pd.concat(flags)
    m = m.join(fl.add_prefix("repere_"))
    w.heading("Indicateurs par tronçon")
    w.csv(m, "indicateurs_troncons", "niveau, variabilités, corrélations au cercle, sensibilités calendaires, "
          "stabilité, couverture et repères par tronçon")
    cols = ["niveau_moyen", "variabilite_hebdo", "variabilite_interannuelle", "variabilite_residuelle",
            "corr_profil_cercle", "corr_residu_cercle", "stabilite_profil", "evolution_specifique", "sens_vacances_ete",
            "sens_noel", "sens_ferie_semaine", "sens_pont", "part_reconstruite"]
    s = m.groupby("direction")[cols].describe(percentiles=[0.1, 0.5, 0.9]).stack(0, future_stack=True) \
        .reset_index().rename(columns={"level_1": "indicateur"})
    s = s[["direction", "indicateur", "count", "mean", "10%", "50%", "90%", "min", "max"]]
    w.table(s, "Distribution des indicateurs entre tronçons, par sens", "indicateurs_troncons_distribution",
            index_columns=2, max_rows=40)
    rep = m[m[[c for c in m.columns if c.startswith("repere_")]].any(axis=1)]
    keep = ["direction", "unit_id"] + (["libelle"] if "libelle" in m else []) + \
        [c for c in m.columns if c.startswith("repere_")] + ["corr_profil_cercle", "corr_residu_cercle",
                                                             "variabilite_residuelle", "evolution_specifique",
                                                             "part_reconstruite"]
    w.table(rep[keep].sort_values(["direction", "unit_id"]), "Tronçons repérés (déciles extrêmes des indicateurs ; "
            "repères non exclusifs)", "troncons_reperes", index_columns=2, max_rows=60)
    w.find("segment_flags", {c.replace("repere_", ""): int(m[c].sum()) for c in m.columns if c.startswith("repere_")})
    w.find("segment_resid_corr_with_ring", {d: float(g["corr_residu_cercle"].median()) for d, g in m.groupby("direction")})
    w.find("segment_profile_corr_with_ring", {d: float(g["corr_profil_cercle"].median()) for d, g in m.groupby("direction")})
    rc = m[["corr_residu_cercle", "part_reconstruite", "variabilite_residuelle"]].corr(method="spearman")
    w.find("resid_var_vs_reconstruction_spearman", float(rc.loc["variabilite_residuelle", "part_reconstruite"]))
    return m


def _pairs_long(c: pd.DataFrame, n: pd.DataFrame, dist: np.ndarray, label: str, method: str, minn: int) -> pd.DataFrame:
    i, j = np.triu_indices(len(c), 1)
    cv, nv = c.to_numpy()[i, j], n.to_numpy()[i, j]
    ok = nv >= minn
    return pd.DataFrame({"unit_i": c.index[i][ok], "unit_j": c.columns[j][ok], "transformation": label, "methode": method,
                         "r": cv[ok], "n_communes": nv[ok].astype(int), "distance": dist[i, j][ok]})


def _correlations(w, panel, z) -> None:
    cfg = panel.cfg
    sp = cfg.spatial
    longs, mats = [], {}
    for d, g in z.groupby("direction"):
        units = panel.topo[panel.topo["unit_id"].isin(g["unit_id"].unique())].sort_values("position")["unit_id"].tolist()
        units += sorted(set(g["unit_id"].unique()) - set(units))
        dist = topological_distance(panel.topo, units)
        for col, lab in TRANSFO.items():
            wide = g.pivot_table(index="week_start", columns="unit_id", values=col).reindex(columns=units)
            for method in ("pearson", "spearman"):
                c, n = T.corr_matrix(wide, method, sp.min_common_weeks)
                c = c.where(n >= sp.min_common_weeks)
                mats[(d, lab, method)] = (c, units)
                longs.append(_pairs_long(c, n, dist, lab, method, sp.min_common_weeks).assign(direction=d))
    L = pd.concat(longs, ignore_index=True)
    w.heading("Corrélations hebdomadaires entre tronçons")
    w.csv(L, "correlations_paires_troncons", "corrélation de chaque paire de tronçons d'un même sens (transformation, "
          "méthode, effectif commun, distance topologique)")
    s = L.assign(classe=np.select([L["distance"] <= sp.neighbour_max_distance, L["distance"] >= sp.far_min_distance],
                                  ["voisins", "éloignés"], "intermédiaires"))
    summ = s.groupby(["direction", "transformation", "methode", "classe"])["r"].describe(
        percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).reset_index()
    w.table(summ[summ["methode"] == "pearson"].drop(columns="methode"), "Corrélations entre tronçons voisins, "
            "intermédiaires et éloignés (Pearson ; Spearman dans le CSV)", "correlations_voisins_eloignes",
            index_columns=3, max_rows=40)
    w.csv(summ, "correlations_voisins_eloignes_toutes_methodes", "résumé des corrélations par classe de distance")
    bydist = L.groupby(["direction", "transformation", "methode", "distance"])["r"].agg(
        n_paires="size", mediane="median", q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75)).reset_index()
    w.csv(bydist, "correlation_selon_distance", "corrélation médiane et quartiles par distance topologique")
    for d in sorted(L["direction"].unique()):
        sub = s[(s["direction"] == d) & (s["methode"] == "pearson")]
        w.find(f"pair_corr_{d}", {f"{t_}|{c_}": float(g["r"].median()) for (t_, c_), g in
                                  sub.groupby(["transformation", "classe"])})
    # Stabilité entre années (résidus).
    st_rows, mean_rows = [], []
    for d, g in z.groupby("direction"):
        units = sorted(g["unit_id"].unique())
        per_year = {}
        for y, gy in g.groupby("iso_year"):
            wide = gy.pivot_table(index="week_start", columns="unit_id", values="r").reindex(columns=units)
            c, n = T.corr_matrix(wide, "pearson", sp.per_year_min_common_weeks)
            c = c.where(n >= sp.per_year_min_common_weeks)
            per_year[y] = T.upper(c.to_numpy())
            mean_rows.append({"direction": d, "iso_year": y, "paires": int(np.isfinite(per_year[y]).sum()),
                              "corr_residuelle_moyenne": np.nanmean(per_year[y]),
                              "corr_residuelle_mediane": np.nanmedian(per_year[y])})
        ys = sorted(per_year)
        for i, a in enumerate(ys):
            for b in ys[i + 1:]:
                r, n = T.pair_corr(per_year[a], per_year[b])
                st_rows.append({"direction": d, "année_1": a, "année_2": b, "paires_communes": n,
                                "corr_des_matrices": r})
    w.table(pd.DataFrame(mean_rows), "Corrélation résiduelle moyenne entre tronçons, par année", "correlation_residuelle_par_annee",
            index_columns=2)
    st = pd.DataFrame(st_rows)
    w.table(st, "Stabilité des structures de corrélation résiduelle entre années : corrélation entre les matrices "
            "(triangles supérieurs) de deux années", "stabilite_matrices_residuelles", index_columns=3, max_rows=40)
    if len(st):
        w.find("resid_matrix_stability_median", {d: float(g["corr_des_matrices"].median()) for d, g in st.groupby("direction")})
    # Figures : matrices (normalisé, résidu) et corrélation selon la distance.
    dirs = sorted(L["direction"].unique())
    fig, axes = S.figure(len(dirs), 2, height=3.1 * len(dirs) + 0.7)
    for i, d in enumerate(dirs):
        for j, lab in enumerate(("normalisé", "sans saisonnalité (résidu)")):
            c, units = mats[(d, lab, "pearson")]
            V.heatmap(axes[i, j], c.to_numpy(), None, None, "Pearson", diverging=True, vmax=1.0)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            S.labels(axes[i, j], f"{d} — {lab} ({len(units)} tronçons)", "tronçons (ordre topologique)",
                     "tronçons (ordre topologique)")
    S.suptitle(fig, "Corrélations hebdomadaires entre tronçons, ordonnés selon l'anneau",
               f"{min(cfg.years)}-{max(cfg.years)} ; paires avec au moins {sp.min_common_weeks} semaines communes "
               "(cases blanches : effectif insuffisant)")
    w.fig(fig, "matrices_correlation_troncons", "Matrices de corrélation de Pearson entre tronçons d'un même sens, "
          "pour le profil normalisé et pour le résidu sans niveau ni saisonnalité ; tronçons dans l'ordre physique.")
    fig, axes = S.figure(1, len(dirs), height=3.3, sharey=True)
    tcol = {"brut": "#7f7f7f", "normalisé": "#1f5fbf", "sans niveau annuel": "#1a9e5c",
            "sans saisonnalité (résidu)": "#e8731a"}
    for ax, d in zip(axes[0], dirs):
        for lab, col in tcol.items():
            g = bydist[(bydist["direction"] == d) & (bydist["transformation"] == lab) & (bydist["methode"] == "pearson")]
            ax.plot(g["distance"], g["mediane"], color=col, lw=1.3, label=lab)
            ax.fill_between(g["distance"], g["q25"], g["q75"], color=col, alpha=0.15, lw=0)
        ax.axhline(0, color="#222222", lw=0.6)
        S.labels(ax, f"Sens {d}", "distance topologique (tronçons)", "corrélation de Pearson")
    S.suptitle(fig, "Corrélation hebdomadaire entre tronçons selon la distance topologique",
               "médiane et quartiles des paires à chaque distance ; " f"{min(cfg.years)}-{max(cfg.years)}")
    S.legend_below(fig, axes, ncol=4)
    w.fig(fig, "correlation_distance", "Médiane (trait) et quartiles (bande) des corrélations entre tronçons en "
          "fonction de leur distance topologique, pour les quatre transformations.", legend_rows=1)


# =========================================================================== regroupement
def _feature_distance(metrics: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    cols = ["amplitude_profil", "variabilite_interannuelle", "variabilite_residuelle", "sens_vacances_ete",
            "sens_noel", "sens_ferie_semaine", "sens_pont", "corr_profil_cercle"]
    X = metrics[cols].astype(float)
    X = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
    X = X.fillna(0.0).to_numpy()
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    return D, metrics["unit_id"].tolist()


def _distances(z: pd.DataFrame, units: list[str], fset: str, years: list[int], minc: int,
               weeks_sel: np.ndarray | None = None) -> np.ndarray:
    g = z[z["unit_id"].isin(units)]
    if fset == "profile":
        g = g[g["iso_year"].isin(years)]
        if weeks_sel is not None:
            g = g[g["week_start"].isin(weeks_sel)]
        wide = g.groupby(["iso_week", "unit_id"])["z"].mean().unstack().reindex(columns=units)
        return T.corr_distance(wide, 20)
    wide = g.pivot_table(index="week_start", columns="unit_id", values="r").reindex(columns=units)
    if weeks_sel is not None:
        wide = wide.reindex(weeks_sel)
        wide.index = np.arange(len(wide))             # tirages avec remise : index rendu unique
    return T.corr_distance(wide, minc)


def _clustering(w, panel, z, metrics) -> None:
    cfg = panel.cfg
    cl = cfg.clustering
    ks = list(range(cl.k_min, cl.k_max + 1))
    units = metrics["unit_id"].tolist()
    dirs = metrics.set_index("unit_id")["direction"]
    rng = np.random.default_rng(cfg.uncertainty.seed)
    weeks = np.array(sorted(z["week_start"].unique()))
    blocks = T.week_blocks(weeks, cfg.uncertainty.block_weeks)
    ub = np.unique(blocks)
    rows, labels_all = [], {}
    for fset in cl.feature_sets:
        if fset == "features":
            D, _ = _feature_distance(metrics)
        else:
            D = _distances(z, units, fset, cfg.comparison_years, cfg.spatial.min_common_weeks)
        labs = T.average_linkage(D, ks)
        boots = {k: [] for k in ks}
        for b in range(cl.n_boot):
            if fset == "features":
                sub = np.sort(rng.choice(len(units), int(0.8 * len(units)), replace=False))
                lb = T.average_linkage(D[np.ix_(sub, sub)], ks)
                for k in ks:
                    if k in lb and k in labs:
                        boots[k].append(T.adjusted_rand(lb[k], labs[k][sub]))
            else:
                draw = rng.choice(ub, len(ub), replace=True)
                wsel = np.concatenate([weeks[blocks == x] for x in draw])
                Db = _distances(z, units, fset, cfg.comparison_years, max(10, cfg.spatial.min_common_weeks // 2), wsel)
                lb = T.average_linkage(Db, ks)
                for k in ks:
                    if k in lb and k in labs:
                        boots[k].append(T.adjusted_rand(lb[k], labs[k]))
        for k in ks:
            if k not in labs:
                continue
            lab = labs[k]
            sizes = np.bincount(lab)
            ct = pd.crosstab(lab, dirs.reindex(units).to_numpy())
            purity = float(ct.max(axis=1).sum() / len(lab))
            rows.append({"ensemble": fset, "k": k, "silhouette": T.silhouette(D, lab),
                         "ari_moyen_bootstrap": np.mean(boots[k]) if boots[k] else np.nan,
                         "ari_p10_bootstrap": np.quantile(boots[k], 0.1) if boots[k] else np.nan,
                         "tailles": " / ".join(map(str, sorted(sizes, reverse=True))),
                         "plus_petit_groupe": int(sizes.min()), "purete_sens": purity})
            labels_all[(fset, k)] = lab
    t = pd.DataFrame(rows)
    w.heading("Regroupement exploratoire des tronçons")
    w.p("Trois représentations : profil saisonnier normalisé (distance 1 - corrélation des profils moyens), "
        "co-variations résiduelles (1 - corrélation des résidus hebdomadaires), indicateurs standardisés (amplitude, "
        "variabilités, sensibilités calendaires, proximité au cercle). La « pureté de sens » est la part des tronçons "
        "appartenant au sens majoritaire de leur groupe (1 : les groupes séparent PI et PE). Une silhouette faible "
        "ou une stabilité (ARI) faible indique qu'aucune partition nette n'émerge.")
    w.table(t, "Qualité et stabilité des partitions selon la représentation et le nombre de groupes",
            "classification_qualite", index_columns=2, max_rows=40)
    assign = pd.DataFrame({"unit_id": units, "direction": dirs.reindex(units).to_numpy()})
    for (fset, k), lab in labels_all.items():
        assign[f"{fset}_k{k}"] = lab
    w.csv(assign, "classification_affectations", "groupe de chaque tronçon pour chaque représentation et chaque k")
    best = t.sort_values("silhouette", ascending=False).groupby("ensemble").head(1)
    w.find("clustering_best", {r.ensemble: {"k": int(r.k), "silhouette": r.silhouette, "ari": r.ari_moyen_bootstrap,
                                            "purete_sens": r.purete_sens} for r in best.itertuples()})
    # Figure : qualité selon k, et représentation sur l'anneau de la partition « profil » de meilleure silhouette.
    plt = S.plt()
    fig = plt.figure(figsize=(S.FULL_WIDTH, 5.2))
    axd = fig.subplot_mosaic([["a", "b"]], width_ratios=[1, 1.4])
    ax = axd["a"]
    fcol = {"profile": "#1f5fbf", "residual_corr": "#e8731a", "features": "#1a9e5c"}
    for fset, g in t.groupby("ensemble"):
        ax.plot(g["k"], g["silhouette"], "-o", color=fcol.get(fset, "#555555"), ms=3, lw=1.2, label=f"{fset} silhouette")
        ax.plot(g["k"], g["ari_moyen_bootstrap"], "--s", color=fcol.get(fset, "#555555"), ms=3, lw=1.0,
                label=f"{fset} stabilité (ARI)")
    S.labels(ax, "Silhouette et stabilité", "nombre de groupes k", "indice (sans unité)")
    ax = axd["b"]
    pick = best[best["ensemble"] == "profile"]
    if len(pick):
        k = int(pick["k"].iloc[0])
        lab = labels_all[("profile", k)]
        pos = metrics.set_index("unit_id").reindex(units)
        for yi, d in enumerate(sorted(set(dirs))):
            m = dirs.reindex(units).to_numpy() == d
            p = pos["position"].to_numpy("float64")[m]
            for c in np.unique(lab):
                mm = lab[m] == c
                ax.scatter(p[mm], np.full(mm.sum(), yi), s=26, color=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
                           label=f"groupe {c + 1}" if yi == 0 else None, edgecolor="white", lw=0.4)
        ax.set_yticks(range(len(set(dirs))), sorted(set(dirs)))
        ax.set_ylim(-0.6, len(set(dirs)) - 0.4)
        S.labels(ax, f"Groupes « profil » (k = {k}, silhouette maximale a posteriori)", "position sur l'anneau", "sens")
    S.suptitle(fig, "Regroupement exploratoire des tronçons", "classification hiérarchique (lien moyen) ; aucune partition "
               "n'est retenue ; stabilité par bootstrap par blocs de semaines")
    S.legend_below(fig, list(axd.values()), ncol=4)
    w.fig(fig, "regroupement_troncons", "Gauche : silhouette et stabilité (ARI bootstrap) des partitions selon k et la "
          "représentation. Droite : groupes de la représentation « profil » de meilleure silhouette, placés selon la "
          "position des tronçons sur chaque anneau.", legend_rows=3)
