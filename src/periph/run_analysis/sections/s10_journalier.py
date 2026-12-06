"""10 — Désagrégation journalière : coefficients, stabilité, niveaux de repli, erreurs journalières.

Prévision journalière = niveau hebdomadaire × coefficient journalier (rapport moyenne du jour / moyenne de la
semaine, estimé avant la prévision initiale, D20), puis bornage conservant la moyenne journalière. Erreurs
journalières : moyenne des heures communes d'un (jour, tronçon) suffisamment couvert, toutes prévisions évaluées
sur les mêmes cellules dans un groupe d'horizon.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.run_analysis.cells import DOW
from periph.run_analysis.plots import period_text
from periph.run_analysis.sections import _common as C

DAY_TYPES = ["mon", "tue", "wed", "thu", "fri", "sat", "sun", "holiday"]


def build(w) -> None:
    an = w.an
    per = period_text(an)
    w.p("Le coefficient journalier d'un jour est le rapport entre sa moyenne de k et la moyenne de sa semaine. Il est "
        "estimé une fois par année simulée, sur les données antérieures à la prévision initiale, selon une hiérarchie "
        "de repli (niveau 0 le plus détaillé). Les prévisions journalières de A, B et C partagent donc les mêmes "
        "coefficients : leurs écarts journaliers proviennent uniquement de leurs niveaux hebdomadaires.")
    _coefficients(w, per)
    _stability(w)
    _levels(w)
    if an.cells is None:
        w.unavailable("erreurs journalières", "facteurs de forme non reconstruits (option --no-shapes ou échec)")
        return
    _errors(w, per)
    _curves(w, per)


def _coefficients(w, per) -> None:
    an = w.an
    w.heading("Coefficients journaliers estimés")
    frames = []
    for y in an.ev.years:
        d = an.art.csv(f"weekly/{y}/ring/daily_coefficient_stats.csv")
        if d is not None:
            frames.append(d.assign(year=y))
    if not frames:
        w.unavailable("coefficients journaliers", "weekly/<année>/ring/daily_coefficient_stats.csv absents")
        return
    d = pd.concat(frames, ignore_index=True)
    d0 = d[d["level"] == 0]
    piv = d0.pivot_table(index=["year", "direction", "vacation_week_category"], columns="day_type",
                         values="value").reset_index()
    piv = piv[["year", "direction", "vacation_week_category"] + [c for c in DAY_TYPES if c in piv.columns]]
    w.table(piv, "Coefficients journaliers du cercle (niveau 0 : sens × type de jour × catégorie de semaine), par "
            "année simulée", "coefficients_cercle", index_columns=3,
            sources=[f"weekly/{y}/ring/daily_coefficient_stats.csv" for y in an.ev.years])
    cats = sorted(d0["vacation_week_category"].astype(str).unique())
    y = max(an.ev.years)
    fig, axes = S.figure(1, 2, height=3.4, sharey=True)
    for ax, dname in zip(axes[0], ["PI", "PE"]):
        g = d0[(d0["direction"] == dname) & (d0["year"] == y)]
        x = np.arange(len(DAY_TYPES))
        wd = 0.8 / max(len(cats), 1)
        for i, c in enumerate(cats):
            gc = g[g["vacation_week_category"].astype(str) == c].set_index("day_type").reindex(DAY_TYPES)
            ax.bar(x - 0.4 + wd * (i + 0.5), gc["value"], wd * 0.92, yerr=gc["std"] / np.sqrt(gc["n"].clip(lower=1)),
                   color=S.shades(S.DIRECTION[dname], len(cats))[i], label=c, error_kw={"lw": 0.5})
        ax.axhline(1, color="#333333", lw=0.7)
        ax.set_xticks(x, ["lun", "mar", "mer", "jeu", "ven", "sam", "dim", "férié"])
        S.labels(ax, f"Sens {dname}", "type de jour", "coefficient (jour / semaine)")
    S.suptitle(fig, f"Coefficients journaliers du cercle — modèle de {y}", "barres d'erreur : erreur-type ; légende : "
               "catégorie de semaine")
    S.legend_below(fig, axes, ncol=5)
    w.fig(fig, "coefficients_journaliers", f"Coefficients journaliers estimés pour {y} par sens, type de jour et "
          "catégorie de semaine.", legend_rows=1)
    seg = [an.art.csv(f"weekly/{yy}/segment/daily_coefficient_stats.csv") for yy in an.ev.years]
    seg = [s.assign(year=yy) for s, yy in zip(seg, an.ev.years) if s is not None]
    if seg:
        s = pd.concat(seg, ignore_index=True)
        s = s[s["level"] == 0]
        t = s.groupby(["year", "day_type"])["value"].describe()[["count", "mean", "std", "min", "25%", "50%", "75%",
                                                                 "max"]].reset_index()
        t["_o"] = t["day_type"].map({d: i for i, d in enumerate(DAY_TYPES)})
        w.table(t.sort_values(["year", "_o"]).drop(columns="_o"),
                "Dispersion entre tronçons des coefficients journaliers (approche tronçon, niveau 0)",
                "coefficients_troncons_synthese", formats={"count": "int"}, index_columns=2,
                sources=[f"weekly/{yy}/segment/daily_coefficient_stats.csv" for yy in an.ev.years],
                synthesis="statistiques descriptives par type de jour ; valeurs détaillées dans les CSV sources")


def _stability(w) -> None:
    an = w.an
    w.heading("Stabilité entre périodes d'estimation")
    rows = []
    for y in an.ev.years:
        for ap in an.ev.approaches:
            d = an.art.csv(f"weekly/{y}/{ap}/daily_coefficient_stability.csv")
            if d is None:
                continue
            q = d["cv_between_periods"].describe(percentiles=[0.5, 0.9])
            rows.append({"année": y, "approach": ap, "coefficients": int(q["count"]),
                         "périodes": int(d["n_periods"].median()), "CV médian": q["50%"], "CV P90": q["90%"],
                         "CV max": q["max"], "écart-type médian": d["std_between_periods"].median()})
    if not rows:
        w.unavailable("stabilité des coefficients", "fichiers daily_coefficient_stability.csv absents")
        return
    w.p("Chaque coefficient est réestimé séparément sur plusieurs sous-périodes de l'historique ; le coefficient de "
        "variation entre périodes mesure sa stabilité (un CV élevé signale un coefficient fragile).")
    w.table(pd.DataFrame(rows), "Stabilité des coefficients journaliers entre périodes d'estimation",
            "stabilite_coefficients", formats={"CV médian": "pct", "CV P90": "pct", "CV max": "pct"}, index_columns=2,
            sources=[f"weekly/{y}/{a}/daily_coefficient_stability.csv" for y in an.ev.years for a in an.ev.approaches])
    y = max(an.ev.years)
    d = an.art.csv(f"weekly/{y}/ring/daily_coefficient_stability.csv")
    if d is not None:
        top = d.sort_values("cv_between_periods", ascending=False).head(10)
        w.table(top, f"Les dix coefficients du cercle les moins stables ({y})", formats={"cv_between_periods": "pct"},
                index_columns=3)


def _levels(w) -> None:
    an = w.an
    w.heading("Niveaux de repli utilisés")
    rows = []
    for y in an.ev.years:
        for ap in an.ev.approaches:
            d = an.art.csv(f"weekly/{y}/{ap}/levels_used.csv")
            if d is not None:
                d = d.assign(year=y, approach=ap)
                d["part"] = d["n"] / d.groupby("table")["n"].transform("sum")
                rows.append(d)
    if not rows:
        w.unavailable("niveaux de repli", "levels_used.csv absents")
        return
    t = pd.concat(rows, ignore_index=True)[["year", "approach", "table", "level", "n", "part"]]
    w.table(t, "Niveau de la hiérarchie de repli utilisé pour chaque cellule (table daily : coefficients journaliers ; "
            "hourly : profils horaires ; spatial : parts spatiales)", "niveaux_repli",
            formats={"part": "pct", "n": "int"}, index_columns=3)


def _errors(w, per) -> None:
    an = w.an
    g = C.compare_group(an)
    w.heading("Erreurs journalières par jour de la semaine et type de jour")
    w.p(f"Comparaisons sur les mêmes cellules : groupe d'horizon {g} semaine(s) pour B et C (A est sa version unique, "
        "oracles inclus). L'oracle `weekly_actual` (niveau hebdomadaire réel désagrégé) isole l'erreur des coefficients "
        "journaliers et des profils ; `daily_actual` (niveau journalier réel) celle des seuls profils horaires et parts "
        "spatiales : à la maille journalière, son erreur est nulle par construction sur les cellules observées.")
    dow = C.fine(an, "day", "dow", g)
    dt = C.fine(an, "day", "day_type", g)
    w.csv(pd.concat([dow.assign(breakdown="dow"), dt.assign(breakdown="day_type")]), "erreurs_journalieres_jour")
    aps = [a for a in an.ev.approaches]
    fig, axes = S.figure(1, len(aps), height=3.4, sharey=True)
    for ax, ap in zip(axes[0], aps):
        C.lines(ax, dow, "group", approach=ap, xorder=DOW)
        ax.set_xticks(range(7), ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"])
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "jour de la semaine", "MAE journalière (points)")
    S.suptitle(fig, "MAE journalière par jour de la semaine", per + f" ; groupe d'horizon {g}")
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "mae_journaliere_jour", "MAE journalière par jour de la semaine (mêmes cellules pour toutes les "
          "prévisions).", legend_rows=2)
    w.attach("erreurs_journalieres_jour.csv")
    w.table(C.pivot_table(dt, "group"), "MAE journalière par type de jour (points de k)", index_columns=2,
            source=w.rel(w.dir / "erreurs_journalieres_jour.csv"))
    w.heading("Effets calendaires")
    rows = []
    for b in ("holiday", "bridge", "vacation_day", "vacation_week_category", "month", "congestion_class", "direction"):
        f = C.fine(an, "day", b, g)
        rows.append(f.assign(breakdown=b))
    t = pd.concat(rows, ignore_index=True)
    w.csv(t, "erreurs_journalieres_contexte")
    keep = t[t["breakdown"].isin(["holiday", "bridge", "vacation_day", "vacation_week_category", "direction"])]
    p = keep.pivot_table(index=["approach", "label"], columns=["breakdown", "group"], values="mae")
    p.columns = [f"{a}: {b}" for a, b in p.columns]
    w.table(p.reset_index(), "MAE journalière par contexte calendaire et par sens (points de k)", index_columns=2,
            source=w.rel(w.dir / "erreurs_journalieres_contexte.csv"),
            synthesis="MAE seules ; effectifs, RMSE et biais dans le CSV")
    m = t[t["breakdown"] == "month"].assign(group=lambda x: x["group"].astype(int))
    fig, axes = S.figure(1, len(aps), height=3.2, sharey=True)
    for ax, ap in zip(axes[0], aps):
        C.lines(ax, m, "group", approach=ap)
        ax.set_xticks(range(1, 13))
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "mois", "MAE journalière (points)")
    S.suptitle(fig, "MAE journalière par mois", per + f" ; groupe d'horizon {g}")
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "mae_journaliere_mois", "MAE journalière par mois du jour cible.", legend_rows=2)
    w.attach("erreurs_journalieres_contexte.csv")
    _by_horizon(w, per)


def _by_horizon(w, per) -> None:
    an = w.an
    s = an.cells.sums
    s = s[(s["granularity"] == "day") & (s["breakdown"] == "overall")]
    from periph.run_analysis.cells import pooled
    from periph.run_analysis.plots import horizon_sort_key
    t = pooled(s, ["approach", "strategy", "method", "horizon_group"])
    disp = C.display(an)
    t = t[t["strategy"].eq("oracle") | t.apply(lambda r: r["method"] in disp.get(r["strategy"], []), axis=1)]
    t["label"] = t["strategy"] + " " + t["method"].astype(str)
    p = t.pivot_table(index=["approach", "label"], columns="horizon_group", values="mae")
    p = p[sorted(p.columns, key=horizon_sort_key)].reset_index()
    w.table(p, "MAE journalière par groupe d'horizon (chaque colonne : ensemble de cellules propre au groupe, commun "
            "aux prévisions de la colonne ; colonnes en ordre numérique)", "mae_journaliere_horizon", index_columns=2)


def _curves(w, per) -> None:
    an = w.an
    c = an.cells.curves
    if c is None or c.empty:
        w.unavailable("courbes journalières", "aucune courbe enregistrée")
        return
    w.heading("Courbes journalières réelles et prévues (cercle)")
    c = c.assign(fs=c["forecast"] * c["n"], as_=c["actual"] * c["n"])
    d = c.groupby(["target_iso_year", "approach", "strategy", "method", "direction", "day"], observed=True)[
        ["n", "fs", "as_"]].sum().reset_index()
    d["forecast"] = d["fs"] / d["n"]
    d["actual"] = d["as_"] / d["n"]
    days = {y: an.shapes.days(y)["date"].to_numpy() if "date" in an.shapes.days(y) else None for y in an.ev.years}
    for y in an.ev.years:
        dy = d[(d["target_iso_year"] == y) & (d["approach"] == "segment")]
        if dy.empty:
            continue
        x = days[y]
        fig, axes = S.figure(2, 1, height=6.0, sharex=True)
        for ax, dname in zip(axes[:, 0], ["PI", "PE"]):
            g = dy[dy["direction"] == dname]
            ref = g.drop_duplicates("day").sort_values("day")
            xs = x[ref["day"].to_numpy()] if x is not None else ref["day"]
            ax.plot(xs, ref["actual"], color=S.STRATEGY["observed"], lw=1.4, label="réel (cellules observées)")
            labs = (g["strategy"] + " " + g["method"].astype(str))
            cols = C.colors(labs)
            for lab, gl in g.assign(label=labs).groupby("label"):
                if lab.startswith("oracle daily"):
                    continue
                gl = gl.sort_values("day")
                xx = x[gl["day"].to_numpy()] if x is not None else gl["day"]
                ax.plot(xx, gl["forecast"], color=cols[lab], lw=0.9, ls=":" if lab.startswith("oracle") else "-",
                        label=lab)
            S.labels(ax, f"Sens {dname}", "jour", "k journalier moyen (%)")
        S.suptitle(fig, f"Moyennes journalières réelles et prévues — {y}", "approche tronçon agrégée par sens, sur les "
                   "cellules communes ; B et C au plus petit horizon évalué")
        S.legend_below(fig, axes, ncol=3)
        w.fig(fig, f"courbes_journalieres_{y}", f"Moyenne journalière de k par sens en {y} : réel et prévisions "
              "(désagrégation des niveaux hebdomadaires).", legend_rows=2)
