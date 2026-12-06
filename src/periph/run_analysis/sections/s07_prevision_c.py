"""07 — Prévision indépendante C : réajustements périodiques, anomalie récente, comparaison avec A et B."""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.run_analysis import stats as st
from periph.run_analysis.plots import period_text

KEY = ["tkey", "horizon_weeks", "issue_sequence"]


def build(w) -> None:
    an, ev = w.an, w.an.ev
    cfg = an.art.weekly.rolling
    per = period_text(an)
    base = ev.base_b
    w.p(f"Variantes exécutées : " + "; ".join(
        f"`{m.name}` (modèle de base `{m.base_method}`, anomalie récente sur {m.anomaly_window_weeks} semaine(s)"
        + (f", atténuée avec une demi-vie de {m.anomaly_half_life_weeks:g} semaines" if m.anomaly_half_life_weeks else "")
        + ")" for m in cfg.methods) + f". Réajustement toutes les {cfg.retrain_every_weeks} émissions ; aucune autre "
        "fréquence ni fenêtre n'a été testée dans cette simulation. Les comparaisons portent sur les mêmes lignes "
        "(unité, semaine cible, émission).")
    b_best = {ap: an.findings.get(f"B_best_{ap}", (None,))[0] for ap in ev.approaches}
    frames = {}
    for ap in ev.approaches:
        c = ev.load(ap, "C", columns=["method", "tkey", "horizon_weeks", "issue_sequence", "issue_date", "pred", "err"],
                    target_cols=["direction", "target_start", "target_iso_year", "month"], a_errors=[base])
        if c.empty:
            continue
        if b_best.get(ap):
            b = ev.load(ap, "B", columns=["method", "tkey", "horizon_weeks", "issue_sequence", "pred", "err"],
                        methods=[b_best[ap]]).rename(columns={"err": "errB", "pred": "predB"})
            c = c.merge(b[KEY + ["errB", "predB"]], on=KEY, how="left")
        frames[ap] = c
    if not frames:
        w.unavailable("prévision C", "aucune prévision C comparable")
        return
    w.heading("Performances des variantes")
    rows = []
    for ap, c in frames.items():
        pa = st.paired(c, f"errA_{base}", "err", ["method"]).assign(approach=ap, référence=f"A {base}")
        rows.append(pa)
        if "errB" in c:
            pb = st.paired(c, "errB", "err", ["method"]).assign(approach=ap, référence=f"B {b_best[ap]}")
            rows.append(pb)
    t = pd.concat(rows, ignore_index=True).rename(columns={"mae_1": "MAE référence", "mae_2": "MAE C",
                                                          "diff_mae": "écart C − réf.", "share_2_better": "part améliorée",
                                                          "share_2_worse": "part dégradée"})
    w.table(t[["approach", "method", "référence", "n", "MAE référence", "MAE C", "écart C − réf.", "ci_low", "ci_high",
               "part améliorée", "part dégradée", "bias_2"]],
            "Variantes C face à la base A et à la variante B la plus précise a posteriori (mêmes lignes, tous horizons)",
            "C_vs_A_B", formats={"part améliorée": "pct", "part dégradée": "pct", "n": "int"}, index_columns=3)
    for ap, g in t[t["référence"].str.startswith("A")].groupby("approach"):
        bst = g.sort_values("MAE C").iloc[0]
        an.findings[f"C_best_{ap}"] = (bst["method"], bst["MAE C"], bst["MAE référence"], bst["ci_low"], bst["ci_high"])
        w.p(f"Approche {S.APPROACH_LABEL.get(ap, ap)} : `{bst['method']}` obtient une MAE de {bst['MAE C']:.3f} contre "
            f"{bst['MAE référence']:.3f} pour A `{base}` sur les mêmes lignes ({st.ci_text(bst['ci_low'], bst['ci_high'])}).")
    _over_issues(w, frames, base, b_best, per)
    _by_month(w, frames, base, b_best, per)
    _tracking(w, frames, base, b_best, per)


def _over_issues(w, frames, base, b_best, per) -> None:
    an = w.an
    w.heading("Évolution des erreurs au fil des émissions")
    ts = an.art.csv("weekly/coverage/training_set_by_fit.csv")
    refits = pd.Series(dtype="datetime64[ns]")
    if ts is not None:
        from periph.run_analysis.sections.s04_apprentissage import parse_fit
        refits = pd.Series([parse_fit(f)["issue_local"] for f in ts["fit"] if f.startswith("C:")]).dropna().dt.normalize()
    fig, axes = S.figure(len(frames), 1, height=3.0 * len(frames) + 0.6)
    tabs = []
    for ax, (ap, c) in zip(axes[:, 0], frames.items()):
        for i, (m, g) in enumerate(c.groupby("method")):
            s = g.groupby("issue_date")[["err", f"errA_{base}"] + (["errB"] if "errB" in g else [])].apply(
                lambda x: x.abs().mean())
            ax.plot(s.index, s["err"], color=S.shades(S.STRATEGY["C"], 2)[i % 2], lw=1.1, label=f"C {m}")
            tabs.append(s.reset_index().assign(approach=ap, method=m))
            if i == 0:
                ax.plot(s.index, s[f"errA_{base}"], color=S.STRATEGY["A"], lw=1, label=f"A {base}")
                if "errB" in s:
                    ax.plot(s.index, s["errB"], color=S.STRATEGY["B"], lw=1, label=f"B {b_best[ap]}")
        for d in refits.unique():
            ax.axvline(d, color="#cccccc", lw=0.5, zorder=0)
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "date d'émission",
                 "MAE des cibles émises (points)")
    S.suptitle(fig, "MAE par date d'émission (toutes cibles émises ce jour-là)",
               per + " ; traits verticaux gris : réajustements de C ; mêmes lignes pour A, B et C")
    S.legend_below(fig, axes, ncol=4)
    w.fig(fig, "C_mae_par_emission", "MAE de C, de la base A et de la meilleure variante B par date d'émission.",
          legend_rows=1)
    t = pd.concat(tabs, ignore_index=True)
    w.csv(t, "C_mae_par_emission")
    w.attach("C_mae_par_emission.csv")


def _by_month(w, frames, base, b_best, per) -> None:
    w.heading("Périodes d'amélioration et de dégradation")
    rows = []
    for ap, c in frames.items():
        rows.append(st.paired(c, f"errA_{base}", "err", ["method", "month"]).assign(approach=ap, référence="A"))
        if "errB" in c:
            rows.append(st.paired(c, "errB", "err", ["method", "month"]).assign(approach=ap, référence="B"))
    t = pd.concat(rows, ignore_index=True)
    w.csv(t, "C_par_mois")
    fig, axes = S.figure(len(frames), 2, height=3.0 * len(frames) + 0.6)
    for i, (ap, g) in enumerate(t.groupby("approach")):
        for j, ref in enumerate(["A", "B"]):
            ax = axes[i, j]
            gr = g[g["référence"] == ref]
            for k, (m, gm) in enumerate(gr.groupby("method")):
                x = gm["month"].to_numpy() + (k - 0.5) * 0.3
                ax.bar(x, gm["diff_mae"], 0.3, color=S.shades(S.STRATEGY["C"], 2)[k % 2], label=f"C {m}")
                ax.errorbar(x, gm["diff_mae"], yerr=[gm["diff_mae"] - gm["ci_low"], gm["ci_high"] - gm["diff_mae"]],
                            fmt="none", ecolor="#333333", lw=0.6)
            ax.axhline(0, color="#333333", lw=0.8)
            ax.set_xticks(range(1, 13))
            S.labels(ax, f"{S.APPROACH_LABEL.get(ap, ap)} : C − {ref}" + (f" ({base})" if ref == "A" else
                                                                         f" ({b_best.get(ap)})"),
                     "mois de la semaine cible", "écart de MAE (points)")
    S.suptitle(fig, "Gains et pertes de C par mois de la cible", per + " ; < 0 : C meilleure ; IC 95 % bootstrap")
    S.legend_below(fig, axes, ncol=2)
    w.fig(fig, "C_gains_par_mois", "Écart de MAE de C face à A et à B par mois de la semaine cible.", legend_rows=1)
    w.table(t.pivot_table(index=["approach", "référence", "method"], columns="month", values="diff_mae").reset_index(),
            "Écart de MAE de C (C − référence) par mois de la semaine cible (points ; < 0 : C meilleure)",
            source=w.rel(w.dir / "C_par_mois.csv"), synthesis="écarts seuls ; effectifs et IC dans le CSV",
            index_columns=3)


def _tracking(w, frames, base, b_best, per) -> None:
    an, ev = w.an, w.an.ev
    w.heading("Suivi des changements de niveau (horizon 1 semaine)")
    ap = "ring" if "ring" in frames else next(iter(frames))
    c = frames[ap]
    h1 = c[c["horizon_weeks"] == 1]
    if h1.empty:
        w.unavailable("suivi des changements de niveau", "aucune prévision C à l'horizon 1")
        return
    t = ev.targets[(ev.targets["approach"] == ap) & ev.targets["pair_ok"]]
    fig, axes = S.figure(2, 1, height=5.8, sharex=True)
    for ax, d in zip(axes[:, 0], ["PI", "PE"]):
        td = t[t["direction"] == d].sort_values("target_start")
        if td.empty:
            continue
        ax.plot(td["target_start"], td["actual"], color=S.STRATEGY["observed"], lw=1.6, marker=".", ms=3, label="réel")
        ax.plot(td["target_start"], td[f"predA_{base}"], color=S.STRATEGY["A"], lw=1, label=f"A {base}")
        g = h1[h1["direction"] == d]
        for k, (m, gm) in enumerate(g.groupby("method")):
            gm = gm.sort_values("target_start")
            ax.plot(gm["target_start"], gm["pred"], color=S.shades(S.STRATEGY["C"], 2)[k % 2], lw=1, label=f"C {m} (h = 1)")
        if "predB" in g:
            gb = g.drop_duplicates("tkey").sort_values("target_start")
            ax.plot(gb["target_start"], gb["predB"], color=S.STRATEGY["B"], lw=1, label=f"B {b_best[ap]} (h = 1)")
        S.labels(ax, f"Sens {d}", "semaine cible", "k hebdomadaire (%)")
    S.suptitle(fig, f"Suivi du niveau à une semaine — approche {S.APPROACH_LABEL.get(ap, ap)}", per)
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "C_suivi_niveau", "Réel hebdomadaire et prévisions à une semaine de C et B, comparés à la prévision "
          "initiale A.", legend_rows=2)
