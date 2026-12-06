"""11 — Désagrégation horaire : profils, stabilité, erreurs par heure, pointe, semaines exemples.

Prévision horaire = niveau journalier prévu × profil horaire (part relative de chaque heure, estimée avant la
prévision initiale), bornée en conservant la moyenne journalière. Les semaines exemples sont choisies par des
critères explicites et déterministes, documentés dans la légende de chaque figure.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.run_analysis.cells import DOW
from periph.run_analysis.plots import heatmap, period_text
from periph.run_analysis.sections import _common as C

DAY_TYPES = ["mon", "tue", "wed", "thu", "fri", "sat", "sun", "holiday"]


def build(w) -> None:
    an = w.an
    per = period_text(an)
    w.p("Le profil horaire d'un type de jour est le rapport entre le k de chaque heure et la moyenne du jour, estimé "
        "par tronçon avec repli hiérarchique, sur les données antérieures à la prévision initiale. Comme pour les "
        "coefficients journaliers, A, B et C partagent les mêmes profils.")
    _profiles(w)
    if an.cells is None:
        w.unavailable("erreurs horaires", "facteurs de forme non reconstruits")
        return
    _errors(w, per)
    _examples(w, per)


def _profiles(w) -> None:
    an = w.an
    w.heading("Profils horaires estimés et stabilité")
    y = max(an.ev.years)
    st_ = an.art.csv(f"weekly/{y}/ring/hourly_profile_stability.csv")
    if st_ is None:
        w.unavailable("profils horaires", f"weekly/{y}/ring/hourly_profile_stability.csv absent")
        return
    fig, axes = S.figure(1, 2, height=3.5, sharey=True)
    for ax, d in zip(axes[0], ["PI", "PE"]):
        g = st_[st_["direction"] == d]
        cols = S.shades(S.DIRECTION[d], len(DAY_TYPES))
        for i, dt in enumerate(DAY_TYPES):
            gd = g[g["day_type"] == dt].sort_values("hour")
            if gd.empty:
                continue
            ax.plot(gd["hour"], gd["mean_of_periods"], color=cols[i], lw=1.1, label=dt)
            ax.fill_between(gd["hour"], gd["min"], gd["max"], color=cols[i], alpha=0.08, lw=0)
        ax.set_xticks(range(0, 24, 3))
        S.labels(ax, f"Sens {d}", "heure locale", "k horaire / k moyen du jour")
    S.suptitle(fig, f"Profils horaires moyens par type de jour — modèle de {y}",
               "moyenne des périodes d'estimation ; bande : minimum-maximum entre périodes")
    S.legend_below(fig, axes, ncol=8)
    w.fig(fig, "profils_horaires", "Profils horaires agrégés par sens et type de jour, et leur variation entre "
          "périodes d'estimation.", legend_rows=1)
    w.attach(f"weekly/{y}/ring/hourly_profile_stability.csv")
    rows = []
    for yy in an.ev.years:
        for ap in an.ev.approaches:
            d = an.art.csv(f"weekly/{yy}/{ap}/hourly_profile_stability.csv")
            if d is None:
                continue
            d = d.assign(peak=d["hour"].between(7, 9) | d["hour"].between(16, 19))
            for pk, g in d.groupby("peak"):
                q = g["cv_between_periods"]
                rows.append({"année": yy, "approach": ap, "heures": "pointe" if pk else "hors pointe",
                             "valeurs": len(g), "CV médian": q.median(), "CV P90": q.quantile(0.9), "CV max": q.max()})
    w.table(pd.DataFrame(rows), "Stabilité des profils horaires entre périodes d'estimation (coefficient de "
            "variation)", "stabilite_profils", formats={"CV médian": "pct", "CV P90": "pct", "CV max": "pct"},
            index_columns=3, sources=[f"weekly/{yy}/{a}/hourly_profile_stability.csv" for yy in an.ev.years
                                      for a in an.ev.approaches])
    hp = an.art.csv(f"weekly/{y}/segment/hourly_profile_stats.csv")
    if hp is not None:
        t = hp.groupby(["level", "level_keys"]).agg(valeurs=("value", "size"), n_médian=("n", "median"),
                                                    std_médian=("std", "median")).reset_index()
        w.table(t, f"Tables de profils horaires {y} par niveau de repli (effectifs d'estimation)",
                formats={"valeurs": "int"}, index_columns=2, source=f"weekly/{y}/segment/hourly_profile_stats.csv",
                synthesis="synthèse par niveau ; profils détaillés dans le CSV source")


def _errors(w, per) -> None:
    an = w.an
    g = C.compare_group(an)
    w.heading("Erreurs horaires par heure, jour et période de pointe")
    h = C.fine(an, "hour", "hour", g).assign(group=lambda x: x["group"].astype(int))
    pk = C.fine(an, "hour", "peak", g)
    cg = C.fine(an, "hour", "congestion_class", g)
    w.csv(pd.concat([h.assign(breakdown="hour"), pk.assign(breakdown="peak"), cg.assign(breakdown="congestion")]),
          "erreurs_horaires")
    aps = list(an.ev.approaches)
    fig, axes = S.figure(2, len(aps), height=5.8, sharex="row")
    for j, ap in enumerate(aps):
        C.lines(axes[0, j], h, "group", approach=ap)
        C.lines(axes[1, j], h, "group", y="bias", approach=ap)
        axes[1, j].axhline(0, color="#333333", lw=0.7)
        S.labels(axes[0, j], f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "", "MAE horaire (points)")
        S.labels(axes[1, j], "Biais (prévision − réel)", "heure locale", "biais (points)")
        for ax in axes[:, j]:
            ax.set_xticks(range(0, 24, 3))
    S.suptitle(fig, "Erreur horaire selon l'heure de la journée", per + f" ; groupe d'horizon {g} ; mêmes cellules")
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "mae_par_heure", "MAE et biais horaires par heure locale.", legend_rows=2)
    w.attach("erreurs_horaires.csv")
    w.table(C.pivot_table(pk, "group", ["creuse", "pointe"]).merge(
        C.pivot_table(cg, "group"), on=["approach", "label"]),
        "MAE horaire en heures creuses / de pointe (jours ouvrés 7 h-10 h et 16 h-20 h, convention d'analyse) et "
        "par classe de congestion du réel (points)", index_columns=2, source=w.rel(w.dir / "erreurs_horaires.csv"))
    dh = C.fine(an, "hour", "dow_hour", g)
    dh[["dow", "hour"]] = dh["group"].str.split("|", expand=True).astype(int)
    ap = "segment" if "segment" in aps else aps[0]
    labs = C.order_labels(dh["label"])
    labs = [l for l in labs if not l.startswith("oracle daily")][:4]
    fig, axes = S.figure(len(labs), 1, height=1.9 * len(labs) + 0.8)
    for ax, lab in zip(axes[:, 0], labs):
        g_ = dh[(dh["approach"] == ap) & (dh["label"] == lab)]
        piv = g_.pivot_table(index="dow", columns="hour", values="mae").reindex(index=range(7), columns=range(24))
        heatmap(ax, piv.to_numpy(), range(24), ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"], "MAE (points)",
                xstep=2)
        S.labels(ax, lab, "heure locale", "")
    S.suptitle(fig, f"MAE horaire par jour et heure — approche {S.APPROACH_LABEL.get(ap, ap)}",
               per + f" ; groupe d'horizon {g}")
    w.fig(fig, "carte_jour_heure", "Carte thermique de la MAE horaire (jour de la semaine × heure).")
    w.csv(dh, "erreurs_jour_heure")
    w.attach("erreurs_jour_heure.csv")


def _week_choice(an) -> pd.DataFrame:
    """Semaines exemples (approche tronçon, plus petit horizon) : critères explicites et déterministes."""
    t = an.ev.targets
    t = t[(t["approach"] == "ring") & t["pair_ok"]] if "ring" in an.ev.approaches else t[t["pair_ok"]]
    base = an.ev.base_b
    wk = t.groupby("target_start").agg(year=("target_iso_year", "first"), cat=("vacation_week_category", "first"),
                                       hol=("n_holidays", "first"), errA=(f"predA_{base}", "first"),
                                       act=("actual", "first"))
    e = (t[f"predA_{base}"] - t["actual"]).abs().groupby(t["target_start"]).mean()
    wk["absA"] = e
    picks = []
    normal = wk[(wk["cat"] == "normale") & (wk["hol"] == 0)]
    if len(normal):
        med = normal["absA"].median()
        picks.append(("semaine ordinaire", (normal["absA"] - med).abs().idxmin(),
                      "semaine « normale » sans jour férié dont l'erreur de A est la plus proche de la médiane"))
    vac = wk[wk["cat"].str.contains("vacances") & ~wk["cat"].str.startswith("pre")]
    if len(vac):
        picks.append(("semaine de vacances", vac["absA"].sub(vac["absA"].median()).abs().idxmin(),
                      "semaine de vacances dont l'erreur de A est la plus proche de la médiane des semaines de vacances"))
    hol = wk[wk["hol"] > 0]
    if len(hol):
        picks.append(("semaine avec jour férié", hol.index[0] if len(hol) == 1 else hol["absA"].idxmax(),
                      "semaine contenant un jour férié où l'erreur de A est la plus forte"))
    picks.append(("meilleure semaine (A)", wk["absA"].idxmin(), "semaine où l'erreur hebdomadaire de A est minimale"))
    picks.append(("pire semaine (A)", wk["absA"].idxmax(), "semaine où l'erreur hebdomadaire de A est maximale"))
    out, seen = [], set()
    for lab, ws, why in picks:
        if ws in seen:
            continue
        seen.add(ws)
        out.append({"exemple": lab, "week_start": ws, "année": int(wk.loc[ws, "year"]), "catégorie": wk.loc[ws, "cat"],
                    "fériés": int(wk.loc[ws, "hol"]), f"|erreur A {base}| cercle": wk.loc[ws, "absA"],
                    "critère": why})
    return pd.DataFrame(out)


def _examples(w, per) -> None:
    an = w.an
    c = an.cells.curves
    if c is None or c.empty:
        w.unavailable("semaines exemples", "aucune courbe horaire enregistrée")
        return
    w.heading("Semaines exemples")
    ex = _week_choice(an)
    w.table(ex, "Semaines exemples et critère de sélection (erreurs mesurées sur le cercle, toutes directions)",
            "semaines_exemples", formats={"week_start": "date"}, index_columns=1)
    for r in ex.itertuples(index=False):
        y = r.année
        days = an.shapes.days(y)
        dd = np.flatnonzero(pd.DatetimeIndex(days["date"]).normalize().isin(
            pd.date_range(r.week_start, periods=7, freq="D")))
        cy = c[(c["target_iso_year"] == y) & (c["approach"] == "segment") & c["day"].isin(dd)]
        if cy.empty:
            continue
        cy = cy.assign(label=cy["strategy"] + " " + cy["method"].astype(str))
        cols = C.colors(cy["label"])
        fig, axes = S.figure(2, 1, height=5.6, sharex=True)
        for ax, dname in zip(axes[:, 0], ["PI", "PE"]):
            g = cy[cy["direction"] == dname]
            ref = g.drop_duplicates("row").sort_values("row")
            x = np.arange(len(ref))
            ax.plot(x, ref["actual"], color=S.STRATEGY["observed"], lw=1.5, label="réel")
            for lab in C.order_labels(g["label"]):
                gl = g[g["label"] == lab].set_index("row").reindex(ref["row"])
                ax.plot(x, gl["forecast"], color=cols[lab], lw=0.9, ls=":" if lab.startswith("oracle") else "-",
                        label=lab)
            ax.set_xticks(np.arange(0, len(ref), 24), [d for d in ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"]]
                          [:len(range(0, len(ref), 24))])
            S.labels(ax, f"Sens {dname}", "jour (graduation à minuit)", "k horaire moyen (%)")
        S.suptitle(fig, f"{r.exemple.capitalize()} — semaine du {pd.Timestamp(r.week_start):%Y-%m-%d}",
                   f"approche tronçon agrégée par sens ; {r.critère}")
        S.legend_below(fig, axes, ncol=3)
        w.fig(fig, f"semaine_{pd.Timestamp(r.week_start):%Y%m%d}", f"{r.exemple.capitalize()} : courbes horaires réelles "
              f"et prévues (critère : {r.critère}).", legend_rows=2)
