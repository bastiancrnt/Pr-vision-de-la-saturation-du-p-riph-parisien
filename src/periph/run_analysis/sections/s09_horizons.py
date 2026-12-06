"""09 — Analyse par horizon : ordre numérique, effet de composition, panel équilibré, effectifs.

À un horizon h ne contribuent que les cibles situées au moins h semaines après une émission : les cibles de
fin d'année dominent les grands horizons. Une MAE qui varie avec h mélange donc l'effet de l'horizon et celui de
la composition des cibles. Deux contrôles : (1) la MAE de A (qui ne dépend pas de h) sur les mêmes lignes que
chaque horizon mesure l'effet de composition seul ; (2) un panel équilibré (cibles disponibles à tous les
horizons retenus) compare les horizons sur exactement les mêmes cibles.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.run_analysis import stats as st
from periph.run_analysis.plots import horizon_sort_key, period_text

SELECTED = [1, 2, 4, 8, 13, 26, 39, 52]


def build(w) -> None:
    an, ev = w.an, w.an.ev
    base = ev.base_b
    per = period_text(an)
    w.p("Horizon h : nombre de semaines entre la semaine de l'émission et la semaine cible (h = 1 : semaine suivant "
        "l'émission). Les horizons sont toujours ordonnés numériquement. La prévision A n'a qu'une version par cible : "
        "sa MAE « à l'horizon h » est calculée sur les mêmes lignes que B et C à cet horizon et ne varie qu'avec la "
        "composition des cibles.")
    frames = {}
    for ap in ev.approaches:
        parts = []
        for s in ("B", "C"):
            meth = an.findings.get(f"{s}_best_{ap}", (None,))[0]
            if meth is None:
                continue
            f = ev.load(ap, s, columns=["method", "tkey", "horizon_weeks", "issue_sequence", "err"], methods=[meth],
                        target_cols=["target_start", "target_iso_year"], a_errors=[base])
            parts.append(f.assign(label=f"{s} {meth}"))
        if parts:
            frames[ap] = pd.concat(parts, ignore_index=True)
    if not frames:
        w.unavailable("analyse par horizon", "aucune prévision B ou C comparable")
        return
    _curves(w, frames, base, per)
    _selected(w, frames, base)
    _balanced(w, frames, base, per)
    _saved_order(w)


def _curves(w, frames, base, per) -> None:
    w.heading("Erreur en fonction de l'horizon et effectifs")
    rows = []
    for ap, f in frames.items():
        p = st.paired(f, f"errA_{base}", "err", ["label", "horizon_weeks"], ci=False).assign(approach=ap)
        rows.append(p)
    t = pd.concat(rows, ignore_index=True).sort_values(["approach", "label", "horizon_weeks"])
    w.csv(t, "mae_par_horizon")
    fig, axes = S.figure(2, len(frames), height=6.0, sharex=True)
    for j, (ap, g) in enumerate(t.groupby("approach")):
        ax, axn = axes[0, j], axes[1, j]
        for lab, gl in g.groupby("label"):
            s = lab[0]
            ax.plot(gl["horizon_weeks"], gl["mae_2"], color=S.STRATEGY[s], lw=1.3, label=lab)
            ax.plot(gl["horizon_weeks"], gl["mae_1"], color=S.STRATEGY["A"], lw=0.9,
                    ls="-" if s == "B" else ":", label=f"A {base} (mêmes lignes que {s})")
            axn.plot(gl["horizon_weeks"], gl["n"], color=S.STRATEGY[s], lw=1, label=f"effectif {s}")
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "", "MAE (points de k)")
        S.labels(axn, "Effectif par horizon", "horizon (semaines)", "prévisions évaluées")
    S.suptitle(fig, "MAE selon l'horizon et effet de composition", per + " ; la courbe A ne dépend que des cibles présentes")
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "mae_horizon", "MAE de B et C par horizon, MAE de A sur les mêmes lignes (effet de composition) et "
          "effectifs.", legend_rows=2)
    w.attach("mae_par_horizon.csv")


def _selected(w, frames, base) -> None:
    w.heading("Horizons de référence")
    rows = []
    for ap, f in frames.items():
        hs = [h for h in SELECTED if h in set(f["horizon_weeks"].unique())]
        g = f[f["horizon_weeks"].isin(hs)]
        rows.append(st.paired(g, f"errA_{base}", "err", ["label", "horizon_weeks"]).assign(approach=ap))
        long = f[f["horizon_weeks"] > 52]
        if len(long):
            rows.append(st.paired(long.assign(horizon_weeks=99), f"errA_{base}", "err", ["label", "horizon_weeks"])
                        .assign(approach=ap))
    t = pd.concat(rows, ignore_index=True)
    t["horizon"] = t["horizon_weeks"].map(lambda h: "> 52" if h == 99 else str(int(h)))
    t = t.sort_values(["approach", "label", "horizon_weeks"])
    w.table(t[["approach", "label", "horizon", "n", "mae_1", "mae_2", "diff_mae", "ci_low", "ci_high",
               "share_2_better"]].rename(columns={"mae_1": f"MAE A {base}", "mae_2": "MAE B/C",
                                                  "share_2_better": "part améliorée"}),
            f"Horizons de référence : MAE des meilleures variantes B et C (a posteriori) et de A `{base}` sur les mêmes "
            "lignes, écart et IC 95 % bootstrap", "horizons_reference", formats={"part améliorée": "pct", "n": "int"},
            index_columns=3)
    missing = [h for h in SELECTED if not any(h in set(f["horizon_weeks"].unique()) for f in frames.values())]
    if missing:
        w.note("Horizons non atteints dans cette simulation (aucune prévision émise à cette distance) : "
               + ", ".join(map(str, missing)) + ".")


def _balanced(w, frames, base, per) -> None:
    w.heading("Panel équilibré : mêmes cibles à tous les horizons")
    rows = []
    for ap, f in frames.items():
        avail = sorted(set(f["horizon_weeks"].unique()))
        hs = [h for h in (1, 2, 4, 8, 13) if h in avail]
        if len(hs) < 2:
            continue
        g = f[f["horizon_weeks"].isin(hs)]
        cnt = g.groupby(["label", "tkey"])["horizon_weeks"].nunique()
        keep = cnt[cnt == len(hs)].reset_index()[["label", "tkey"]]
        g = g.merge(keep, on=["label", "tkey"])
        p = st.paired(g, f"errA_{base}", "err", ["label", "horizon_weeks"]).assign(approach=ap)
        p["cibles"] = p["label"].map(g.groupby("label")["tkey"].nunique())
        rows.append(p)
    if not rows:
        w.unavailable("panel équilibré", "moins de deux horizons de référence atteints")
        return
    t = pd.concat(rows, ignore_index=True)
    w.table(t[["approach", "label", "horizon_weeks", "cibles", "n", "mae_1", "mae_2", "diff_mae", "ci_low",
               "ci_high"]].rename(columns={"mae_1": f"MAE A {base}", "mae_2": "MAE B/C", "horizon_weeks": "horizon"}),
            "Panel équilibré : cibles disponibles aux horizons 1, 2, 4, 8 et 13 (ceux atteints) ; la MAE de A y est "
            "constante par construction", "panel_equilibre", formats={"n": "int", "cibles": "int"}, index_columns=3)
    fig, axes = S.figure(1, t["approach"].nunique(), height=3.2)
    for ax, (ap, g) in zip(axes[0], t.groupby("approach")):
        for lab, gl in g.groupby("label"):
            ax.plot(gl["horizon_weeks"], gl["mae_2"], marker="o", color=S.STRATEGY[lab[0]], label=lab)
            ax.fill_between(gl["horizon_weeks"], gl["mae_1"] + gl["ci_low"], gl["mae_1"] + gl["ci_high"],
                            color=S.STRATEGY[lab[0]], alpha=0.12, lw=0)
            ax.plot(gl["horizon_weeks"], gl["mae_1"], color=S.STRATEGY["A"], lw=0.9, ls="--", label=f"A {base}")
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "horizon (semaines)", "MAE (points de k)")
    S.suptitle(fig, "Panel équilibré : effet de l'horizon seul", per + " ; bande : IC 95 % de la MAE de B/C via l'écart à A")
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "panel_equilibre", "MAE par horizon sur des cibles identiques à tous les horizons retenus.",
          legend_rows=1)
    for ap, g in t.groupby("approach"):
        for lab, gl in g.groupby("label"):
            gl = gl.sort_values("horizon_weeks")
            d = gl["mae_2"].iloc[-1] - gl["mae_2"].iloc[0]
            w.p(f"{S.APPROACH_LABEL.get(ap, ap).capitalize()} — `{lab}` : sur les mêmes cibles, la MAE passe de "
                f"{gl['mae_2'].iloc[0]:.3f} (h = {int(gl['horizon_weeks'].iloc[0])}) à {gl['mae_2'].iloc[-1]:.3f} "
                f"(h = {int(gl['horizon_weeks'].iloc[-1])}), soit {d:+.3f} point ; A `{base}` : {gl['mae_1'].iloc[0]:.3f}.")


def _saved_order(w) -> None:
    an = w.an
    w.heading("Mailles fines : groupes d'horizon en ordre numérique")
    c = an.art.csv("weekly/metrics/cells.csv")
    if c is None:
        w.unavailable("métriques par groupe d'horizon", "weekly/metrics/cells.csv absent")
        return
    g = c[(c["breakdown"] == "overall")]
    g = g.assign(s=g["n"] * g["mae"], horizon_group=g["horizon_group"].astype(str)).groupby(
        ["granularity", "approach", "strategy", "method", "horizon_group"], as_index=False)[["n", "s"]].sum()
    g["mae"] = g["s"] / g["n"]
    piv = g.pivot_table(index=["granularity", "approach", "strategy", "method"], columns="horizon_group",
                        values="mae").reset_index()
    order = sorted([c for c in piv.columns if c not in ("granularity", "approach", "strategy", "method")],
                   key=horizon_sort_key)
    piv = piv[["granularity", "approach", "strategy", "method"] + order]
    w.table(piv, "MAE horaire, journalière et hebdomadaire par tronçon selon le groupe d'horizon (enregistrée par la "
            "simulation, années pondérées par les effectifs ; colonnes en ordre numérique, et non lexicographique "
            "1, 13, 4 comme dans le CSV d'origine)", "cells_par_horizon", index_columns=4,
            sources=["weekly/metrics/cells.csv"])
