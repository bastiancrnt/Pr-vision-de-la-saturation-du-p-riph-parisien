"""05 — Prévision annuelle initiale A : toutes les variantes, chronologies réel / prévision, erreurs détaillées.

Population : semaines cibles comparables (`pair_ok`, critère D22) où la prévision A de référence existe ; toutes
les variantes A sont évaluées sur exactement les mêmes lignes. Prévision comparable = niveau × facteur
d'appariement (mêmes tronçons et heures que le réel observé).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.report.document import pct
from periph.run_analysis import stats as st
from periph.run_analysis.plots import grouped_bars, heatmap, period_text

MONTHS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]


def build(w) -> None:
    an, ev = w.an, w.an.ev
    a = ev.a_long()
    if a.empty:
        w.unavailable("prévision initiale A", "aucune prévision A comparable")
        return
    methods = ev.a_methods
    colors = S.method_colors("A", methods)
    per = period_text(an)
    w.p(f"Variantes évaluées : {', '.join(f'`{m}`' for m in methods)} ; méthode de référence de la configuration : "
        f"`{ev.ref}` (base de la correction B : `{ev.base_b}`). Toutes les variantes sont comparées sur les mêmes "
        f"unités-semaines ({per}). Le classement des variantes ci-dessous est établi **a posteriori** sur les années de "
        "validation : il décrit les performances observées, il ne constitue pas une sélection indépendante.")
    _metrics(w, a, methods)
    _chronology(w, a, methods, colors, per)
    _by_week_month(w, a, methods, colors, per)
    _calendar(w, a, methods, colors, per)
    _residuals(w, a, methods, colors, per)
    _seasonality(w, a, methods, colors, per)
    _worst(w, a)


def _metrics(w, a, methods) -> None:
    ev, an = w.an.ev, w.an
    w.heading("Performances des variantes")
    rows = []
    for yr in [None] + ev.years:
        f = a if yr is None else a[a["target_iso_year"] == yr]
        m = st.metrics(f, ["approach", "method"])
        ref = m[m["method"] == ev.ref].set_index("approach")["mae"]
        m["skill_vs_ref"] = 1 - m["mae"] / m["approach"].map(ref)
        rows.append(m.assign(année="toutes" if yr is None else str(yr)))
    t = pd.concat(rows, ignore_index=True)[["approach", "année", "method", "n", "mae", "rmse", "bias", "std",
                                            "median_ae", "p90_ae", "p95_ae", "skill_vs_ref"]]
    w.table(t, f"Métriques des variantes A par approche et par année (gain relatif de MAE face à `{ev.ref}`, mêmes "
            "lignes)", "metriques_A", formats={"skill_vs_ref": "pct", "n": "int"}, index_columns=3)
    d = st.metrics(a, ["approach", "direction", "method"])
    w.table(d, "Métriques des variantes A par sens (toutes années de validation)", "metriques_A_sens",
            formats={"n": "int"}, index_columns=3)
    allm = t[t["année"] == "toutes"]
    for ap, g in allm.groupby("approach"):
        best = g.sort_values("mae").iloc[0]
        ref = g[g["method"] == ev.ref].iloc[0]
        an.findings[f"A_best_{ap}"] = (best["method"], best["mae"])
        an.findings[f"A_ref_{ap}"] = ref["mae"]
        w.p(f"Approche {S.APPROACH_LABEL.get(ap, ap)} : MAE de la référence `{ev.ref}` = {ref['mae']:.3f} point "
            f"(n = {int(ref['n'])}) ; variante la plus précise a posteriori : `{best['method']}` "
            f"({best['mae']:.3f}, {pct(best['skill_vs_ref'])} face à la référence). Biais de la référence : "
            f"{ref['bias']:+.3f} point.")
    fig, axes = S.figure(1, 2, height=3.0)
    for ax, (ap, g) in zip(axes[0], allm.groupby("approach")):
        g = g.set_index("method").reindex(methods)
        ax.barh(g.index, g["mae"], color=[S.method_colors("A", methods)[m] for m in g.index])
        for i, (m, r) in enumerate(g.iterrows()):
            ax.text(r["mae"], i, f" {r['mae']:.3f}", va="center", fontsize=6.5)
        ax.invert_yaxis()
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)} (n = {int(g['n'].iloc[0])})", "MAE (points de k)", "")
    S.suptitle(fig, "MAE hebdomadaire des variantes de la prévision initiale A", period_text(an) +
               " ; mêmes unités-semaines pour toutes les variantes")
    w.fig(fig, "mae_variantes_A", "MAE hebdomadaire appariée des variantes A, par approche spatiale.")


def _chronology(w, a, methods, colors, per) -> None:
    w.heading("Chronologies réel / prévision")
    w.p("Ces courbes sont la vue principale de la prévision initiale : niveau hebdomadaire réel (observations seules) "
        "et niveau prévu comparable, semaine par semaine. Pour l'approche par tronçon, les courbes montrent la moyenne "
        "des tronçons d'un sens sur les mêmes unités-semaines comparables (réel et prévision), puis trois tronçons "
        "représentatifs.")
    for ap in sorted(a["approach"].unique()):
        g = a[a["approach"] == ap]
        mean = g.groupby(["direction", "target_start", "method"])[["actual", "pred"]].mean().reset_index()
        n_units = g.groupby(["direction", "target_start"])["unit_id"].nunique()
        fig, axes = S.figure(2, 1, height=6.0, sharex=True)
        for ax, d in zip(axes[:, 0], ["PI", "PE"]):
            gd = mean[mean["direction"] == d]
            if gd.empty:
                continue
            act = gd.drop_duplicates("target_start").sort_values("target_start")
            ax.plot(act["target_start"], act["actual"], color=S.STRATEGY["observed"], lw=1.8, marker=".", ms=3,
                    label="réel observé", zorder=5)
            for m in methods:
                gm = gd[gd["method"] == m].sort_values("target_start")
                ax.plot(gm["target_start"], gm["pred"], color=colors[m], lw=1.1, label=f"A {m}")
            sub = f"Sens {d}" + (f" — moyenne de {int(n_units.loc[d].median())} tronçons (médiane par semaine)"
                                  if ap == "segment" and d in n_units.index.get_level_values(0) else "")
            S.labels(ax, sub, "semaine cible (lundi)", "k hebdomadaire (%)")
        S.suptitle(fig, f"Prévision initiale A et réel hebdomadaire — approche {S.APPROACH_LABEL.get(ap, ap)}",
                   per + " ; semaines comparables uniquement (trous = semaines non comparables)")
        S.legend_below(fig, axes, ncol=3)
        w.fig(fig, f"chronologie_A_{ap}", f"Niveau hebdomadaire réel et prévisions A ({S.APPROACH_LABEL.get(ap, ap)}), "
              "par sens.", legend_rows=2)
    seg = a[a["approach"] == "segment"]
    ev = w.an.ev
    if len(seg):
        mae = seg[seg["method"] == ev.ref].groupby("unit_id")["err"].apply(lambda s: s.abs().mean()).sort_values()
        picks = {"le mieux prédit": mae.index[0], "médian": mae.index[len(mae) // 2], "le moins bien prédit": mae.index[-1]}
        fig, axes = S.figure(3, 1, height=7.2, sharex=True)
        for ax, (lab, u) in zip(axes[:, 0], picks.items()):
            gu = seg[seg["unit_id"] == u]
            act = gu.drop_duplicates("target_start").sort_values("target_start")
            ax.plot(act["target_start"], act["actual"], color=S.STRATEGY["observed"], lw=1.6, marker=".", ms=3,
                    label="réel observé", zorder=5)
            for m in methods:
                gm = gu[gu["method"] == m].sort_values("target_start")
                ax.plot(gm["target_start"], gm["pred"], color=colors[m], lw=1, label=f"A {m}")
            S.labels(ax, f"Tronçon {u} ({gu['direction'].iloc[0]}) — {lab} par `{ev.ref}` (MAE {mae[u]:.2f})",
                     "semaine cible", "k (%)")
        S.suptitle(fig, "Prévision initiale A sur trois tronçons représentatifs",
                   f"sélection : MAE de `{ev.ref}` minimale, médiane et maximale parmi les tronçons ; " + per)
        S.legend_below(fig, axes, ncol=3)
        w.fig(fig, "chronologie_A_troncons", "Réel et prévisions A pour les tronçons le mieux prédit, médian et le "
              "moins bien prédit par la référence.", legend_rows=2)


def _by_week_month(w, a, methods, colors, per) -> None:
    w.heading("Erreurs par semaine ISO et par mois")
    fig, axes = S.figure(2, 1, height=5.6, sharex=True)
    for ax, (ap, g) in zip(axes[:, 0], a.groupby("approach")):
        m = st.metrics(g, ["method", "target_iso_week"], quantiles=False)
        for meth in methods:
            gm = m[m["method"] == meth]
            ax.plot(gm["target_iso_week"], gm["mae"], color=colors[meth], lw=1.1, marker=".", ms=3, label=f"A {meth}")
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "semaine ISO cible", "MAE (points de k)")
    S.suptitle(fig, "MAE de la prévision initiale par semaine ISO", per + " ; années regroupées")
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "mae_A_semaine_iso", "MAE des variantes A par semaine ISO cible.", legend_rows=2)
    t = st.metrics(a, ["approach", "method", "target_iso_week"], quantiles=False)
    w.csv(t, "mae_A_semaine_iso")
    w.attach("mae_A_semaine_iso.csv")
    fig, axes = S.figure(1, 2, height=3.0)
    tabs = []
    for ax, (ap, g) in zip(axes[0], a.groupby("approach")):
        m = st.metrics(g, ["method", "month"], quantiles=False)
        piv = m.pivot(index="method", columns="month", values="mae").reindex(methods)
        heatmap(ax, piv.to_numpy(), [MONTHS[int(c) - 1] for c in piv.columns], piv.index, "MAE (points)", annotate=True,
                fmt="{:.1f}")
        for lab in ax.get_xticklabels():
            lab.set_rotation(90)
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "mois (jeudi de la semaine)", "")
        tabs.append(m.assign(approach=ap))
    S.suptitle(fig, "MAE mensuelle des variantes A", per)
    w.fig(fig, "mae_A_mois", "MAE des variantes A par mois de la semaine cible.")
    t = pd.concat(tabs, ignore_index=True)
    w.table(t.pivot_table(index=["approach", "method"], columns="month", values="mae").reset_index(),
            "MAE mensuelle des variantes A (points de k)", "mae_A_mois", index_columns=2)


def _calendar(w, a, methods, colors, per) -> None:
    w.heading("Erreurs selon les vacances et les jours fériés")
    a = a.assign(férié=np.where(a["n_holidays"] > 0, "semaine avec férié", "semaine sans férié"))
    t1 = st.metrics(a, ["approach", "vacation_week_category", "method"], quantiles=False)
    t2 = st.metrics(a, ["approach", "férié", "method"], quantiles=False)
    w.table(t1, "Métriques A par catégorie de vacances de la semaine cible", "mae_A_vacances", index_columns=3)
    w.table(t2, "Métriques A selon la présence d'un jour férié dans la semaine", "mae_A_feries", index_columns=3)
    fig, axes = S.figure(2, 2, height=5.6)
    for i, (ap, g) in enumerate(t1.groupby("approach")):
        cats = sorted(g["vacation_week_category"].unique())
        grouped_bars(axes[0, i], cats, {f"A {m}": g[g["method"] == m].set_index("vacation_week_category")["mae"]
                     .reindex(cats).to_numpy() for m in methods}, {f"A {m}": colors[m] for m in methods})
        for lab in axes[0, i].get_xticklabels():
            lab.set_rotation(30)
            lab.set_ha("right")
        S.labels(axes[0, i], f"Vacances — {S.APPROACH_LABEL.get(ap, ap)}", "", "MAE (points)")
        g2 = t2[t2["approach"] == ap]
        cats2 = sorted(g2["férié"].unique())
        grouped_bars(axes[1, i], cats2, {f"A {m}": g2[g2["method"] == m].set_index("férié")["mae"].reindex(cats2)
                     .to_numpy() for m in methods}, {f"A {m}": colors[m] for m in methods})
        S.labels(axes[1, i], f"Jours fériés — {S.APPROACH_LABEL.get(ap, ap)}", "", "MAE (points)")
    S.suptitle(fig, "Erreurs de la prévision initiale selon le calendrier", per)
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "mae_A_calendrier", "MAE des variantes A selon la catégorie de vacances et la présence de jours "
          "fériés dans la semaine cible.", legend_rows=2)


def _residuals(w, a, methods, colors, per) -> None:
    w.heading("Résidus, biais et nuages de points")
    fig, axes = S.figure(1, 2, height=3.1)
    for ax, (ap, g) in zip(axes[0], a.groupby("approach")):
        lim = np.nanquantile(np.abs(g["err"]), 0.995)
        bins = np.linspace(-lim, lim, 50)
        for m in methods:
            ax.hist(g.loc[g["method"] == m, "err"], bins=bins, histtype="step", lw=1.2, color=colors[m], density=True,
                    label=f"A {m}")
        ax.axvline(0, color="#333333", lw=0.8)
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "erreur = prévision − réel (points)", "densité")
    S.suptitle(fig, "Distribution des résidus de la prévision initiale", per)
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "residus_A", "Distribution des erreurs hebdomadaires des variantes A.", legend_rows=2)
    b = st.metrics(a, ["approach", "target_iso_year", "direction", "method"], quantiles=False)
    w.table(b.pivot_table(index=["approach", "target_iso_year", "direction"], columns="method", values="bias")
            .reset_index(), "Biais moyen des variantes A par approche, année et sens (points ; > 0 : surestimation)",
            "biais_A", index_columns=3)
    for ap, g in a.groupby("approach"):
        n = len(methods)
        ncol = 3
        nrow = int(np.ceil(n / ncol))
        fig, axes = S.figure(nrow, ncol, height=2.4 * nrow + 0.6)
        lo, hi = np.nanquantile(g[["actual", "pred"]].to_numpy(), [0.001, 0.999])
        for ax, m in zip(axes.ravel(), methods):
            gm = g[g["method"] == m]
            if ap == "segment" and len(gm) > 3000:
                ax.hexbin(gm["actual"], gm["pred"], gridsize=40, extent=(lo, hi, lo, hi), mincnt=1, cmap="Blues",
                          bins="log")
            else:
                ax.scatter(gm["actual"], gm["pred"], s=6, alpha=0.6, color=colors[m])
            ax.plot([lo, hi], [lo, hi], color="#c92a2a", lw=0.8)
            r = np.corrcoef(gm["actual"], gm["pred"])[0, 1] if len(gm) > 2 else np.nan
            S.labels(ax, f"{m} (r = {r:.3f})", "réel (k %)", "prévision (k %)")
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        S.suptitle(fig, f"Réel et prévision A — approche {S.APPROACH_LABEL.get(ap, ap)}",
                   per + f" ; n = {len(g) // max(n, 1)} unités-semaines par variante ; diagonale rouge : prévision parfaite")
        w.fig(fig, f"nuages_A_{ap}", f"Nuages de points réel / prévision des variantes A ({S.APPROACH_LABEL.get(ap, ap)}).")


def _seasonality(w, a, methods, colors, per) -> None:
    w.heading("Capacité à reproduire la saisonnalité")
    rows = []
    for (ap, d, m), g in a.groupby(["approach", "direction", "method"]):
        s = g.groupby("target_start")[["actual", "pred"]].mean()
        if len(s) < 3:
            continue
        rows.append({"approach": ap, "direction": d, "method": m, "semaines": len(s),
                     "corrélation réel / prévision": s["actual"].corr(s["pred"]),
                     "écart-type réel": s["actual"].std(), "écart-type prévu": s["pred"].std(),
                     "rapport d'amplitude": s["pred"].std() / s["actual"].std(),
                     "corrélation des variations": s["actual"].diff().corr(s["pred"].diff())})
    t = pd.DataFrame(rows)
    w.table(t, "Reproduction de la saisonnalité : corrélation et amplitude des séries hebdomadaires moyennes "
            "(rapport d'amplitude = écart-type prévu / écart-type réel)", "saisonnalite_A", index_columns=3)
    fig, axes = S.figure(1, 2, height=3.2)
    for ax, d in zip(axes[0], ["PI", "PE"]):
        g = a[(a["direction"] == d) & (a["approach"] == "ring")]
        if g.empty:
            g = a[a["direction"] == d]
        prof = g.groupby(["method", "target_iso_week"])[["actual", "pred"]].mean().reset_index()
        act = prof.drop_duplicates("target_iso_week")
        ax.plot(act["target_iso_week"], act["actual"], color=S.STRATEGY["observed"], lw=1.8, label="réel observé")
        for m in methods:
            pm = prof[prof["method"] == m]
            ax.plot(pm["target_iso_week"], pm["pred"], color=colors[m], lw=1, label=f"A {m}")
        S.labels(ax, f"Sens {d}", "semaine ISO", "k hebdomadaire moyen (%)")
    S.suptitle(fig, "Profil annuel moyen : réel et prévision initiale", per + " ; moyenne des années de validation "
               "par semaine ISO (approche cercle)")
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "profil_annuel_A", "Profil annuel moyen (par semaine ISO) du réel et des variantes A.", legend_rows=2)


def _worst(w, a) -> None:
    ev = w.an.ev
    w.heading("Semaines particulièrement mal prédites")
    ref = a[a["method"] == ev.ref]
    rows = []
    for ap, g in ref.groupby("approach"):
        s = g.groupby(["direction", "target_start", "target_iso_week", "vacation_week_category", "n_holidays"]).agg(
            unités=("unit_id", "size"), réel=("actual", "mean"), prévision=("pred", "mean"),
            mae=("err", lambda x: x.abs().mean()), biais=("err", "mean")).reset_index()
        rows.append(s.sort_values("mae", ascending=False).head(12).assign(approach=ap))
    t = pd.concat(rows, ignore_index=True)
    t = t[["approach"] + [c for c in t.columns if c != "approach"]]
    w.table(t, f"Semaines cibles les moins bien prédites par la référence `{ev.ref}` (12 par approche ; MAE moyenne "
            "sur les unités)", "pires_semaines_A", formats={"target_start": "date"}, index_columns=2)
