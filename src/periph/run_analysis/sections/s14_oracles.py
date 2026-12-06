"""14 — Oracles : définitions, valeurs enregistrées et recalculées, lecture des écarts.

Les oracles utilisent des informations inconnues au moment de la prévision : ils ne sont pas des prévisions mais
des bornes de lecture. Les MAE ne sont pas additives : MAE(prévision) − MAE(oracle) n'est pas « l'erreur du
niveau » au sens strict, seulement l'écart de précision observé quand on remplace l'information prévue par
l'information réelle, toutes choses égales par ailleurs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.run_analysis.plots import period_text
from periph.run_analysis.sections import _common as C


def build(w) -> None:
    an = w.an
    per = period_text(an)
    w.heading("Définitions")
    w.bullets([
        "**weekly_actual** : niveau hebdomadaire réel (moyenne des heures observées, ramenée à l'échelle de la semaine "
        "complète par le facteur d'appariement) désagrégé par les mêmes facteurs de forme que les prévisions. Son "
        "erreur ne provient que des coefficients journaliers, des parts spatiales (cercle) et des profils horaires.",
        "**daily_actual** : moyenne journalière réelle de chaque tronçon désagrégée par les profils horaires. Son erreur "
        "horaire ne provient que des profils horaires ; à la maille journalière, elle est nulle sur les cellules "
        "observées.",
        "Écart prévision − weekly_actual : perte de précision attribuable à l'erreur sur le niveau hebdomadaire, "
        "mesurée sur les mêmes cellules (non additif : les erreurs de niveau et de forme peuvent se compenser).",
    ])
    saved = an.art.csv("weekly/metrics/cells.csv")
    if saved is not None:
        o = saved[(saved["strategy"] == "oracle") & (saved["breakdown"] == "overall")]
        p = o.pivot_table(index=["granularity", "approach", "method", "target_iso_year"], columns="horizon_group",
                          values="mae").reset_index()
        from periph.run_analysis.plots import horizon_sort_key
        hc = sorted([c for c in p.columns if c not in ("granularity", "approach", "method", "target_iso_year")],
                    key=horizon_sort_key)
        w.heading("Valeurs enregistrées par la simulation")
        w.table(p[["granularity", "approach", "method", "target_iso_year"] + hc],
                "MAE des oracles enregistrées par la simulation (chaque groupe d'horizon a son propre ensemble de "
                "cellules communes)", index_columns=4, sources=["weekly/metrics/cells.csv"])
    if an.cells is None:
        w.unavailable("décomposition par les oracles", "métriques des mailles fines non recalculées")
        return
    g = C.compare_group(an)
    w.heading("Lecture des écarts : prévision, weekly_actual, daily_actual")
    rows = []
    for gran in ("hour", "day", "segweek"):
        f = C.fine(an, gran, "overall", g)
        for ap, fa in f.groupby("approach"):
            wa = fa.loc[fa["label"] == "oracle weekly_actual", "mae"]
            da = fa.loc[fa["label"] == "oracle daily_actual", "mae"]
            wa = float(wa.iloc[0]) if len(wa) else np.nan
            da = float(da.iloc[0]) if len(da) else np.nan
            for r in fa.itertuples():
                if r.strategy == "oracle":
                    continue
                rows.append({"maille": gran, "approach": ap, "prévision": r.label, "n": r.n, "MAE prévision": r.mae,
                             "MAE weekly_actual": wa, "MAE daily_actual": da,
                             "écart au weekly_actual": r.mae - wa, "part de la MAE au-delà de l'oracle":
                                 (r.mae - wa) / r.mae if r.mae > 0 else np.nan})
    t = pd.DataFrame(rows)
    t["_g"] = t["maille"].map({"hour": 0, "day": 1, "segweek": 2})
    t = t.sort_values(["_g", "approach", "prévision"]).drop(columns="_g")
    w.table(t, f"Écarts entre prévisions et oracles sur les mêmes cellules (groupe d'horizon {g}, années cumulées)",
            "ecarts_oracles", formats={"n": "int", "part de la MAE au-delà de l'oracle": "pct"}, index_columns=3)
    h = t[t["maille"] == "hour"]
    fig, axes = S.figure(1, h["approach"].nunique(), height=3.6, sharey=True)
    for ax, (ap, gg) in zip(axes[0], h.groupby("approach")):
        gg = gg.reset_index(drop=True)
        x = np.arange(len(gg))
        cols = C.colors(gg["prévision"])
        ax.bar(x, gg["MAE weekly_actual"], color="#cfcfcf", label="MAE de l'oracle weekly_actual (forme seule)")
        ax.bar(x, gg["écart au weekly_actual"], bottom=gg["MAE weekly_actual"],
               color=[cols[p] for p in gg["prévision"]], label="écart dû au niveau hebdomadaire prévu")
        ax.axhline(gg["MAE daily_actual"].iloc[0], color=S.STRATEGY["oracle"], ls=":", lw=1,
                   label="MAE de l'oracle daily_actual (profils seuls)")
        ax.set_xticks(x, gg["prévision"], rotation=30, ha="right")
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "", "MAE horaire (points)")
    S.suptitle(fig, "MAE horaire : part des facteurs de forme et part du niveau prévu",
               per + f" ; groupe d'horizon {g} ; lecture non additive (voir texte)")
    S.legend_below(fig, axes, ncol=2)
    w.fig(fig, "oracles_decomposition", "MAE horaire de chaque prévision comparée à celle des oracles sur les mêmes "
          "cellules.", legend_rows=2)
    for ap, gg in h.groupby("approach"):
        wa = gg["MAE weekly_actual"].iloc[0]
        lo, hi = gg["MAE prévision"].min(), gg["MAE prévision"].max()
        an.findings[f"oracle_hour_{ap}"] = (wa, gg["MAE daily_actual"].iloc[0], lo, hi)
        w.p(f"Approche {S.APPROACH_LABEL.get(ap, ap)} : avec le niveau hebdomadaire réel, la MAE horaire serait "
            f"{wa:.3f} ; les prévisions illustrées obtiennent entre {lo:.3f} et {hi:.3f}. Avec la moyenne journalière "
            f"réelle, elle serait {gg['MAE daily_actual'].iloc[0]:.3f}.")
