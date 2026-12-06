"""06 — Correction hebdomadaire B : variantes, fenêtres, pondérations, atténuation, amplitudes, révisions.

Toutes les comparaisons de cette section opposent une variante B à la prévision A qui lui sert réellement de base
(`correction.base_method`), sur les mêmes lignes (unité, semaine cible, émission) du périmètre commun B/C.
La comparaison avec les autres variantes de A est présentée en section 8.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.report.document import pct
from periph.run_analysis import stats as st
from periph.run_analysis.plots import heatmap, period_text


def variant_table(w_cfg) -> pd.DataFrame:
    from periph.weekly.revision import expand_variants
    return pd.DataFrame([{"method": v.name, "type": "additive" if v.method == "additive" else "multiplicative",
                          "fenêtre": v.window_weeks, "pondération": v.weighting,
                          "demi-vie récence": v.recency_half_life_weeks, "atténuation horizon": v.horizon_decay,
                          "demi-vie atténuation": v.decay_half_life_weeks} for v in expand_variants(w_cfg.correction.variants)])


def build(w) -> None:
    an, ev = w.an, w.an.ev
    base = ev.base_b
    var = variant_table(an.art.weekly)
    per = period_text(an)
    w.p(f"B corrige à chaque émission la prévision initiale `{base}` à partir des écarts observés sur les dernières "
        "semaines complètes de l'année cible (D21). Les variantes exécutées dans cette simulation sont listées ci-dessous "
        "(produit cartésien de la configuration) ; aucune autre fenêtre ou pondération n'a été testée.")
    w.table(var, "Variantes de correction exécutées (paramètres)", "variantes_B", index_columns=1)
    frames = {ap: ev.load(ap, "B", columns=["method", "tkey", "horizon_weeks", "issue_sequence", "issue_date", "pred",
                                             "err"], target_cols=["unit_id", "direction", "target_start",
                                                                  "target_iso_year"], a_errors=[base])
              for ap in ev.approaches}
    frames = {k: v for k, v in frames.items() if not v.empty}
    if not frames:
        w.unavailable("correction B", "aucune prévision B comparable")
        return
    _overall(w, frames, var, base, per)
    _window(w, frames, var, base, per)
    _weighting_decay(w, frames, var, base, per)
    _horizon(w, frames, var, base, per)
    _amplitude(w, frames, var, base, per)
    _saved_revisions(w)
    _examples(w, frames, base, per)


def _overall(w, frames, var, base, per) -> None:
    an = w.an
    w.heading("Comparaison des variantes avec leur base A")
    rows = []
    for ap, f in frames.items():
        p = st.paired(f, f"errA_{base}", "err", ["method"]).assign(approach=ap)
        rows.append(p)
    t = pd.concat(rows, ignore_index=True).merge(var[["method", "type", "fenêtre", "pondération",
                                                      "atténuation horizon"]], on="method")
    t = t.rename(columns={"mae_1": f"MAE A {base}", "mae_2": "MAE B", "diff_mae": "écart B − A",
                          "rel_diff": "écart relatif", "share_2_better": "part améliorée",
                          "share_2_worse": "part dégradée"})
    cols = ["approach", "method", "type", "fenêtre", "pondération", "atténuation horizon", "n", f"MAE A {base}",
            "MAE B", "écart B − A", "écart relatif", "ci_low", "ci_high", "part améliorée", "part dégradée", "bias_2"]
    t = t[cols].sort_values(["approach", "MAE B"])
    w.table(t, f"Variantes B face à leur base `{base}` (mêmes lignes, tous horizons ; IC 95 % bootstrap par semaine "
            "cible de l'écart de MAE)", "B_vs_base", formats={"écart relatif": "pct", "part améliorée": "pct",
                                                              "part dégradée": "pct", "n": "int"}, index_columns=2)
    for ap, g in t.groupby("approach"):
        b = g.iloc[0]
        n_better = int((g["ci_high"] < 0).sum())
        n_worse = int((g["ci_low"] > 0).sum())
        an.findings[f"B_best_{ap}"] = (b["method"], b["MAE B"], b[f"MAE A {base}"], b["ci_low"], b["ci_high"])
        w.p(f"Approche {S.APPROACH_LABEL.get(ap, ap)} : la variante la plus précise a posteriori est `{b['method']}` "
            f"(MAE {b['MAE B']:.3f} contre {b[f'MAE A {base}']:.3f} pour sa base sur les mêmes lignes, écart "
            f"{b['écart B − A']:+.3f}, {st.ci_text(b['ci_low'], b['ci_high'])}). {n_better} variante(s) sur {len(g)} "
            f"améliorent la base avec un intervalle excluant 0, {n_worse} la dégradent.")
    fig, axes = S.figure(1, len(frames), height=4.0)
    for ax, (ap, g) in zip(axes[0], t.groupby("approach")):
        g = g.sort_values("écart B − A")
        y = np.arange(len(g))
        colors = np.where(g["écart B − A"] < 0, S.STRATEGY["C"], "#c92a2a")
        ax.barh(y, g["écart B − A"], color=colors)
        ax.errorbar(g["écart B − A"], y, xerr=[g["écart B − A"] - g["ci_low"], g["ci_high"] - g["écart B − A"]],
                    fmt="none", ecolor="#333333", lw=0.7)
        ax.set_yticks(y, g["method"])
        ax.axvline(0, color="#333333", lw=0.8)
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "MAE B − MAE A base (points ; < 0 : B meilleure)", "")
    S.suptitle(fig, f"Gain de chaque variante B sur sa base `{base}`", per + " ; tous horizons ; barres : IC 95 % "
               "bootstrap par semaine cible")
    w.fig(fig, "B_gain_vs_base", "Écart de MAE entre chaque variante B et la prévision A qu'elle corrige.")


def _window(w, frames, var, base, per) -> None:
    w.heading("Influence de la taille de la fenêtre et du type de correction")
    fam = var[(var["pondération"] == "uniform") & (var["atténuation horizon"] == "none")]
    fig, axes = S.figure(1, len(frames), height=3.2)
    tabs = []
    for ax, (ap, f) in zip(axes[0], frames.items()):
        g = f[f["method"].isin(fam["method"])]
        m = st.metrics(g, ["method"], quantiles=False).merge(fam, on="method")
        a_mae = g.drop_duplicates(["tkey", "horizon_weeks", "issue_sequence"])[f"errA_{base}"].abs().mean()
        for typ, gt in m.groupby("type"):
            gt = gt.sort_values("fenêtre")
            ax.plot(gt["fenêtre"], gt["mae"], marker="o", color=S.STRATEGY["B"] if typ == "additive" else "#9c4a00",
                    ls="-" if typ == "additive" else "--", label=f"B {typ}")
        ax.axhline(a_mae, color=S.STRATEGY["A"], ls=":", label=f"A {base} (mêmes lignes)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(fam["fenêtre"].unique()), [str(x) for x in sorted(fam["fenêtre"].unique())])
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "fenêtre de correction (semaines)", "MAE (points)")
        tabs.append(m.assign(approach=ap))
    S.suptitle(fig, "MAE de B selon la fenêtre de correction", per + " ; pondération uniforme, sans atténuation, tous "
               "horizons")
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "B_fenetre", "MAE des corrections additives et multiplicatives selon la taille de la fenêtre.",
          legend_rows=1)
    t = pd.concat(tabs)
    fig, axes = S.figure(1, len(frames), height=2.6)
    for ax, (ap, g) in zip(axes[0], t.groupby("approach")):
        piv = g.pivot(index="type", columns="fenêtre", values="mae")
        heatmap(ax, piv.to_numpy(), piv.columns, piv.index, "MAE (points)", annotate=True, fmt="{:.3f}")
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "fenêtre (semaines)", "")
    S.suptitle(fig, "Carte thermique : type de correction × fenêtre", per)
    w.fig(fig, "B_carte_fenetre", "MAE de B par type de correction et taille de fenêtre (pondération uniforme, sans "
          "atténuation).")


def _weighting_decay(w, frames, var, base, per) -> None:
    w.heading("Influence de la pondération exponentielle et de l'atténuation selon l'horizon")
    pairs = []
    for _, v in var.iterrows():
        if v["pondération"] == "exponential" or v["atténuation horizon"] == "exponential":
            twin = var[(var["type"] == v["type"]) & (var["fenêtre"] == v["fenêtre"]) & (var["pondération"] == "uniform")
                       & (var["atténuation horizon"] == "none")]
            if len(twin):
                kind = "pondération exponentielle" if v["pondération"] == "exponential" else "atténuation exponentielle"
                pairs.append((twin["method"].iloc[0], v["method"], kind))
    if not pairs:
        w.unavailable("effet de la pondération et de l'atténuation", "aucune variante jumelle dans la configuration")
        return
    rows, curves = [], []
    for ap, f in frames.items():
        for ref, alt, kind in pairs:
            a = f[f["method"] == ref][["tkey", "horizon_weeks", "issue_sequence", "err", "target_start"]]
            b = f[f["method"] == alt][["tkey", "horizon_weeks", "issue_sequence", "err"]]
            m = a.merge(b, on=["tkey", "horizon_weeks", "issue_sequence"], suffixes=("_ref", "_alt"))
            p = st.paired(m, "err_ref", "err_alt", []).assign(approach=ap, référence=ref, variante=alt, effet=kind)
            rows.append(p)
            ph = st.paired(m, "err_ref", "err_alt", ["horizon_weeks"], ci=False).assign(approach=ap, variante=alt,
                                                                                        référence=ref)
            curves.append(ph)
    t = pd.concat(rows, ignore_index=True).rename(columns={"mae_1": "MAE référence", "mae_2": "MAE variante",
                                                          "diff_mae": "écart", "share_2_better": "part améliorée"})
    w.table(t[["approach", "effet", "référence", "variante", "n", "MAE référence", "MAE variante", "écart", "ci_low",
               "ci_high", "part améliorée"]], "Effet isolé de la pondération et de l'atténuation (variante comparée à "
            "sa jumelle uniforme sans atténuation, mêmes lignes)", "B_ponderation_attenuation",
            formats={"part améliorée": "pct", "n": "int"}, index_columns=2)
    c = pd.concat(curves, ignore_index=True)
    fig, axes = S.figure(1, len(frames), height=3.2)
    for ax, (ap, g) in zip(axes[0], c.groupby("approach")):
        for i, ((ref, alt), gg) in enumerate(g.groupby(["référence", "variante"])):
            ax.plot(gg["horizon_weeks"], gg["diff_mae"], lw=1.1, label=f"{alt} − {ref}",
                    color=S.shades(S.STRATEGY["B"], max(2, len(pairs)))[i % max(2, len(pairs))])
        ax.axhline(0, color="#333333", lw=0.8)
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "horizon (semaines)", "écart de MAE (points)")
    S.suptitle(fig, "Effet de la pondération et de l'atténuation selon l'horizon", per + " ; < 0 : la variante "
               "améliore sa jumelle")
    S.legend_below(fig, axes, ncol=2)
    w.fig(fig, "B_ponderation_horizon", "Écart de MAE entre chaque variante pondérée ou atténuée et sa jumelle, par "
          "horizon.", legend_rows=2)


def _horizon(w, frames, var, base, per) -> None:
    w.heading("Gains selon l'horizon, améliorations et dégradations")
    rows = []
    for ap, f in frames.items():
        rows.append(st.paired(f, f"errA_{base}", "err", ["method", "horizon_weeks"], ci=False).assign(approach=ap))
    t = pd.concat(rows, ignore_index=True)
    w.csv(t, "B_par_horizon")
    methods = var["method"].tolist()
    for metric, lab, cmap, center, name in [("rel_diff", "écart relatif de MAE B / A base", S.CMAP_DIV, 0.0, "relatif"),
                                            ("share_2_better", "part des prévisions améliorées", "viridis", None, "ameliorees")]:
        fig, axes = S.figure(len(frames), 1, height=3.4 * len(frames) + 0.4)
        for ax, (ap, g) in zip(axes[:, 0], t.groupby("approach")):
            piv = g.pivot(index="method", columns="horizon_weeks", values=metric).reindex(methods)
            heatmap(ax, 100 * piv.to_numpy(), piv.columns, piv.index, lab + " (%)", cmap=cmap, center=center,
                    xstep=max(1, piv.shape[1] // 13))
            S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "horizon (semaines)", "")
        S.suptitle(fig, f"Carte thermique variante × horizon : {lab}", per + f" ; référence : A `{base}`, mêmes lignes")
        w.fig(fig, f"B_carte_horizon_{name}", f"{lab[:1].upper() + lab[1:]} pour chaque variante B et chaque horizon.")
    w.attach("B_par_horizon.csv")
    sel = t[t["horizon_weeks"].isin([1, 2, 4, 8, 13, 26])]
    w.table(sel.pivot_table(index=["approach", "method"], columns="horizon_weeks", values="rel_diff").reset_index(),
            "Écart relatif de MAE de B face à sa base, horizons 1, 2, 4, 8, 13 et 26 semaines", "B_horizons_choisis",
            formats={c: "pct" for c in [1, 2, 4, 8, 13, 26]}, index_columns=2)


def _amplitude(w, frames, var, base, per) -> None:
    w.heading("Amplitude et signe des corrections")
    rows = []
    fig, axes = S.figure(1, len(frames), height=3.2)
    for ax, (ap, f) in zip(axes[0], frames.items()):
        corr = f["pred"] - f[f"predA_{base}"]
        g = f.assign(corr=corr)
        s = g.groupby("method")["corr"].agg(n="size", moyenne="mean", médiane="median",
                                            abs_moyenne=lambda x: x.abs().mean(),
                                            p95_abs=lambda x: x.abs().quantile(0.95),
                                            part_positive=lambda x: (x > 1e-9).mean(),
                                            part_négative=lambda x: (x < -1e-9).mean(),
                                            part_nulle=lambda x: (x.abs() <= 1e-9).mean()).reset_index()
        rows.append(s.assign(approach=ap))
        show = [m for m in var.sort_values(["type", "fenêtre"])["method"] if m in set(g["method"])][:6]
        lim = np.nanquantile(np.abs(corr), 0.99) or 1
        for i, m in enumerate(show):
            ax.hist(g.loc[g["method"] == m, "corr"].clip(-lim, lim), bins=60, histtype="step", density=True,
                    color=S.shades(S.STRATEGY["B"], len(show))[i], label=m)
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "correction = B − A base (points, prévision comparable)",
                 "densité")
    S.suptitle(fig, "Distribution des amplitudes de correction", per + " ; six variantes représentées")
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "B_amplitudes", "Distribution des corrections appliquées par B à sa base A.", legend_rows=2)
    w.table(pd.concat(rows, ignore_index=True), "Amplitude et signe des corrections B (points de k)", "B_amplitudes",
            formats={"part_positive": "pct", "part_négative": "pct", "part_nulle": "pct", "n": "int"}, index_columns=2)


def _saved_revisions(w) -> None:
    art = w.an.art
    rv = art.csv("weekly/metrics/revisions_by_horizon.csv")
    rs = art.csv("weekly/metrics/revision_stability.csv")
    w.heading("Révisions successives d'une même cible (tables de la simulation)")
    if rs is not None:
        w.table(rs, "Stabilité des versions successives par stratégie et méthode (simulation)",
                source="weekly/metrics/revision_stability.csv", index_columns=4)
    if rv is not None:
        s = rv.groupby(["approach", "strategy", "method"]).apply(
            lambda g: pd.Series({"révisions": g["n"].sum(),
                                 "|révision| moyenne": np.average(g["mean_abs_revision"], weights=g["n"]),
                                 "part améliorée": np.average(g["share_improved"], weights=g["n"]),
                                 "part dégradée": np.average(g["share_degraded"], weights=g["n"])}),
            include_groups=False).reset_index()
        w.table(s, "Effet moyen d'une révision (version n face à la version n − 1 de la même cible), toutes années et "
                "horizons", sources=["weekly/metrics/revisions_by_horizon.csv"],
                synthesis="moyennes pondérées par le nombre de révisions sur les horizons et les années",
                formats={"part améliorée": "pct", "part dégradée": "pct", "révisions": "int"}, index_columns=3)
        fig, axes = S.figure(1, 2, height=3.2)
        for ax, (ap, g) in zip(axes[0], rv[rv["target_iso_year"].astype(str) != "all"].groupby("approach")):
            for (s_, m), gm in g.groupby(["strategy", "method"]):
                h = gm.groupby("horizon_weeks").apply(lambda x: np.average(x["share_improved"], weights=x["n"]),
                                                      include_groups=False)
                ax.plot(h.index, 100 * h.to_numpy(), lw=0.9, color=S.STRATEGY.get(s_, "#777777"), alpha=0.7)
            ax.axhline(50, color="#333333", lw=0.6, ls=":")
            S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "horizon de la nouvelle version (semaines)",
                     "révisions qui réduisent l'erreur (%)")
        from matplotlib.lines import Line2D
        fig.legend(handles=[Line2D([], [], color=S.STRATEGY[s], label=f"{s} (une courbe par méthode)") for s in "BC"],
                   loc="lower center", ncol=2)
        S.suptitle(fig, "Part des révisions qui améliorent la prévision précédente", "révision = nouvelle version d'une "
                   "même cible ; toutes années")
        w.fig(fig, "revisions_ameliorees", "Part des révisions successives qui réduisent l'erreur absolue, par horizon.",
              legend_rows=1)


def _examples(w, frames, base, per) -> None:
    an, ev = w.an, w.an.ev
    w.heading("Exemples de révisions successives")
    ap = "ring" if "ring" in frames else next(iter(frames))
    f = frames[ap]
    year = max(ev.years)
    a_targets = ev.targets[(ev.targets["approach"] == ap) & (ev.targets["target_iso_year"] == year) & ev.targets["pair_ok"]]
    a_targets = a_targets[a_targets["target_iso_week"].between(20, 45)]
    if a_targets.empty:
        w.unavailable("exemples de révisions", "aucune semaine cible comparable en milieu d'année")
        return
    a_targets = a_targets.assign(abs_err=(a_targets[f"predA_{base}"] - a_targets["actual"]).abs())
    picks = []
    for d, g in a_targets.groupby("direction"):
        g = g.sort_values("abs_err")
        picks.append((g.iloc[-1], "erreur initiale maximale"))
        picks.append((g.iloc[len(g) // 2], "erreur initiale médiane"))
    w.p(f"Sélection (déterministe) : année {year}, approche {S.APPROACH_LABEL.get(ap, ap)}, semaines cibles ISO 20 à "
        f"45 (nombreuses versions), pour chaque sens la cible dont l'erreur de la base `{base}` est maximale et celle "
        "dont elle est médiane. Les variantes B illustrées couvrent une fenêtre courte, moyenne, longue et l'atténuation.")
    var_show = [m for m in ["addi_w1", "addi_w4", "addi_w12", "addi_w4_dec8", "mult_w4"] if m in set(f["method"])]
    c = ev.load(ap, "C", columns=["method", "tkey", "issue_date", "pred"], common=False)
    fig, axes = S.figure(len(picks) // 2, 2, height=2.6 * (len(picks) // 2) + 0.8)
    for ax, (row, crit) in zip(axes.ravel(), picks):
        g = f[f["tkey"] == row["tkey"]]
        for i, m in enumerate(var_show):
            gm = g[g["method"] == m].sort_values("issue_date")
            ax.plot(gm["issue_date"], gm["pred"], lw=1, marker=".", ms=2.5,
                    color=S.shades(S.STRATEGY["B"], len(var_show))[i], label=f"B {m}")
        gc = c[c["tkey"] == row["tkey"]]
        for i, (m, gm) in enumerate(gc.groupby("method")):
            gm = gm.sort_values("issue_date")
            ax.plot(gm["issue_date"], gm["pred"], lw=1, ls="--", color=S.shades(S.STRATEGY["C"], 2)[i % 2],
                    label=f"C {m}")
        ax.axhline(row[f"predA_{base}"], color=S.STRATEGY["A"], lw=1.4, label=f"A {base} (figée)")
        ax.axhline(row["actual"], color=S.STRATEGY["observed"], lw=1.4, ls=":", label="réel observé")
        ax.axvline(row["target_start"], color="#999999", lw=0.6)
        S.labels(ax, f"{row['direction']}, semaine {int(row['target_iso_week'])} ({crit})", "date d'émission",
                 "k prévu (%)")
        for lab in ax.get_xticklabels():
            lab.set_rotation(30)
    S.suptitle(fig, "Évolution de la prévision d'une même semaine cible au fil des émissions",
               f"{year}, approche {S.APPROACH_LABEL.get(ap, ap)} ; trait vertical : début de la semaine cible")
    S.legend_below(fig, axes, ncol=4)
    w.fig(fig, "B_exemples_revisions", "Révisions successives de quelques semaines cibles : variantes B, C, base A "
          "figée et réel.", legend_rows=2)
