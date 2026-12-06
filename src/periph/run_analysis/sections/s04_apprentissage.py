"""04 — Ensembles d'apprentissage effectivement utilisés par A (prévision initiale) et C (réajustements),
semaines de comparaison utilisées par B et par l'anomalie de C, dates limites d'information."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.report.document import pct


def parse_fit(label: str) -> dict:
    """`A:2024-annual-20231231T0600` / `C:<méthode>:2024-weekly-20240101T0600` -> stratégie, méthode, émission."""
    parts = label.split(":")
    m = re.search(r"(\d{8})T(\d{4})", label)
    issue = pd.Timestamp(f"{m.group(1)} {m.group(2)[:2]}:{m.group(2)[2:]}") if m else pd.NaT
    return {"strategy": parts[0], "method": parts[1] if len(parts) == 3 else "(toutes méthodes A)", "issue_local": issue}


def build(w) -> None:
    an, art = w.an, w.an.art
    ts = art.csv("weekly/coverage/training_set_by_fit.csv")
    if ts is None:
        w.unavailable("ensembles d'apprentissage", "weekly/coverage/training_set_by_fit.csv absent")
        return
    from periph.weekly.issuance import data_cutoff
    iss = art.weekly.issuance
    ts = pd.concat([ts, pd.DataFrame([parse_fit(f) for f in ts["fit"]])], axis=1)
    ts["first_week"] = pd.to_datetime(ts["first_week"])
    ts["last_week"] = pd.to_datetime(ts["last_week"])
    ts["data_cutoff"] = [data_cutoff(t, iss) if pd.notna(t) else pd.NaT for t in ts["issue_local"]]
    ts["last_week_end"] = ts["last_week"] + pd.Timedelta(days=7)
    ts["margin_days"] = (ts["data_cutoff"] - ts["last_week_end"]).dt.days
    ts["share_reconstructed"] = ts["n_reconstructed"] / ts["n_unit_weeks"]
    w.p("La prévision initiale A est ajustée une fois par année cible sur toutes les semaines exploitables "
        "antérieures à sa date limite d'information ; les méthodes C sont réajustées toutes les "
        f"{art.weekly.rolling.retrain_every_weeks} émissions sur les semaines disponibles à chaque émission (année "
        "cible incluse). B n'a pas d'ensemble d'apprentissage propre : elle corrige A à partir des dernières semaines "
        "complètes de l'année cible (comparaisons appariées sur les cellules observées).")
    w.heading("Périodes d'apprentissage et dates limites d'information")
    tab = ts[["approach", "year", "strategy", "method", "issue_local", "data_cutoff", "first_week", "last_week",
              "margin_days", "n_units", "n_unit_weeks", "n_reconstructed", "share_reconstructed", "sum_weights"]]
    w.table(tab[tab["strategy"] == "A"], "Ensembles d'apprentissage de la prévision initiale A (une ligne par année "
            "et approche) ; marge = date limite − fin de la dernière semaine utilisée (jours)", "ensembles_A",
            formats={"share_reconstructed": "pct", "issue_local": "date", "data_cutoff": "date", "first_week": "date",
                     "last_week": "date"}, index_columns=2)
    leak = ts[ts["margin_days"] < 0]
    an.findings["training_leaks"] = len(leak)
    if len(leak):
        an.anomaly("04", f"{len(leak)} ajustement(s) utilisent une semaine non terminée à la date limite")
    w.p(f"Sur {len(ts)} ajustements, {len(leak)} utilisent une semaine se terminant après la date limite "
        f"d'information (marge minimale {ts['margin_days'].min()} jours, maximale {ts['margin_days'].max()} jours).")
    w.heading("Effectifs par modèle et par date de réajustement")
    c = ts[ts["strategy"] == "C"]
    fig, axes = S.figure(2, 2, height=5.4)
    for i, (ap, g) in enumerate(ts.groupby("approach")):
        ax = axes[0, i]
        for (y, m), gm in g[g["strategy"] == "C"].groupby(["year", "method"]):
            ax.step(gm["issue_local"], gm["n_unit_weeks"], where="post", label=f"C {m}", lw=1.2,
                    color=S.shades(S.STRATEGY["C"], 2)[0 if "anomaly" not in m else 1])
        ga = g[g["strategy"] == "A"]
        ax.scatter(ga["issue_local"], ga["n_unit_weeks"], color=S.STRATEGY["A"], marker="D", zorder=3,
                   label="A (prévision initiale)")
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "date d'émission", "unités-semaines d'apprentissage")
        ax = axes[1, i]
        ax.plot(g.loc[g["strategy"] == "C", "issue_local"], 100 * g.loc[g["strategy"] == "C", "share_reconstructed"],
                ".", color=S.STRATEGY["C"], label="C")
        ax.scatter(ga["issue_local"], 100 * ga["share_reconstructed"], color=S.STRATEGY["A"], marker="D", label="A")
        S.labels(ax, "", "date d'émission", "semaines partiellement reconstruites (%)")
    S.suptitle(fig, "Évolution des ensembles d'apprentissage au cours des années simulées",
               "effectif et part des unités-semaines partiellement reconstruites, par ajustement")
    S.legend_below(fig, axes, ncol=4)
    w.fig(fig, "evolution_ensembles", "Taille des ensembles d'apprentissage (haut) et part des semaines "
          "partiellement reconstruites (bas), pour A et pour chaque réajustement de C.", legend_rows=1)
    w.table(tab[tab["strategy"] == "C"], "Réajustements de C (intégral)", "ensembles_C",
            formats={"share_reconstructed": "pct", "issue_local": "date", "data_cutoff": "date", "first_week": "date",
                     "last_week": "date"}, index_columns=2)
    w.attach("weekly/coverage/training_set_by_fit.csv")
    _targets(w)
    _comparison_weeks(w)


def _targets(w) -> None:
    an, art = w.an, w.an.art
    pol = art.parquet("weekly/coverage/unit_weeks_policy.parquet",
                      columns=["approach", "direction", "iso_year", "week_start", "train_ok", "reconstructed", "y"])
    cal = art.p_parquet("weekly/calendar_weeks.parquet", columns=["week_start", "vacation_week_category", "n_holidays"])
    if pol is None:
        w.unavailable("distribution des cibles d'apprentissage", "unit_weeks_policy.parquet absent")
        return
    w.heading("Distribution des valeurs cibles et contexte calendaire")
    used = pol[pol["train_ok"]]
    fig, axes = S.figure(1, 2, height=3.3)
    for ax, (ap, g) in zip(axes[0], used.groupby("approach")):
        years = sorted(g["iso_year"].unique())
        data = [g.loc[(g["iso_year"] == y) & (g["direction"] == d), "y"].dropna() for y in years for d in ("PI", "PE")]
        pos = [i * 3 + j for i in range(len(years)) for j in (0, 1)]
        bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=False)
        for patch, (i, j) in zip(bp["boxes"], [(i, j) for i in range(len(years)) for j in (0, 1)]):
            patch.set_facecolor(S.DIRECTION["PI" if j == 0 else "PE"])
            patch.set_alpha(0.6)
        ax.set_xticks([i * 3 + 0.5 for i in range(len(years))], [str(y) for y in years])
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "année ISO", "k hebdomadaire cible (%)")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=S.DIRECTION[d], alpha=0.6, label=f"sens {d}") for d in ("PI", "PE")],
               loc="lower center", ncol=2)
    S.suptitle(fig, "Distribution des cibles hebdomadaires d'apprentissage", "unités-semaines retenues (observé + "
               "reconstruit), boîtes P25–P75, moustaches 1,5 × IQR")
    w.fig(fig, "cibles_par_annee", "Distribution des niveaux hebdomadaires cibles par année, sens et approche.",
          legend_rows=1)
    q = used.groupby(["approach", "iso_year", "direction"])["y"].describe(percentiles=[0.1, 0.5, 0.9]).reset_index()
    w.table(q, "Statistiques des cibles hebdomadaires par approche, année et sens (points de k)", "cibles_stats",
            index_columns=3)
    if cal is not None:
        u = used.merge(cal, on="week_start", how="left")
        u["contexte"] = np.where(u["n_holidays"] > 0, "avec férié", "sans férié")
        ct = u.groupby(["approach", "iso_year", "vacation_week_category"]).size().unstack("vacation_week_category",
                                                                                          fill_value=0)
        share = ct.div(ct.sum(axis=1), axis=0)
        w.table(share.reset_index(), "Répartition des semaines d'apprentissage par catégorie de vacances (part de "
                "l'année)", "contexte_calendaire", formats={c: "pct" for c in share.columns}, index_columns=2)
    first_years = sorted(art.weekly.validation_years)
    if len(first_years) > 1:
        ts = art.csv("weekly/coverage/training_set_by_fit.csv")
        a = ts[ts["fit"].str.startswith("A:")]
        rows = []
        for ap, g in a.groupby("approach"):
            g = g.set_index("year")
            y0, y1 = first_years[0], first_years[-1]
            if y0 in g.index and y1 in g.index:
                rows.append({"approche": ap, f"unités-semaines A {y0}": g.loc[y0, "n_unit_weeks"],
                             f"unités-semaines A {y1}": g.loc[y1, "n_unit_weeks"],
                             "semaines ajoutées": g.loc[y1, "n_unit_weeks"] - g.loc[y0, "n_unit_weeks"],
                             f"part reconstruite {y0}": g.loc[y0, "n_reconstructed"] / g.loc[y0, "n_unit_weeks"],
                             f"part reconstruite {y1}": g.loc[y1, "n_reconstructed"] / g.loc[y1, "n_unit_weeks"]})
        if rows:
            w.table(pd.DataFrame(rows), f"Différences entre les ensembles de la prévision initiale {first_years[0]} "
                    f"et {first_years[-1]}", "differences_annees",
                    formats={f"part reconstruite {first_years[0]}": "pct", f"part reconstruite {first_years[-1]}": "pct"})


def _comparison_weeks(w) -> None:
    ev = w.an.ev
    w.heading("Semaines de comparaison utilisées par B et par l'anomalie de C")
    rows = []
    for ap in ev.approaches:
        for s in ("B", "C"):
            f = ev.load(ap, s, columns=["method", "tkey", "issue_sequence", "n_comparison_weeks"], common=False)
            if f.empty:
                continue
            g = f.groupby(["method", "issue_sequence"])["n_comparison_weeks"].mean().reset_index()
            rows.append(g.assign(approach=ap, strategy=s))
    if not rows:
        w.unavailable("semaines de comparaison", "aucune prévision B/C évaluable")
        return
    g = pd.concat(rows, ignore_index=True)
    fig, axes = S.figure(1, 2, height=3.2)
    for ax, (ap, ga) in zip(axes[0], g.groupby("approach")):
        for (s, m), gm in ga.groupby(["strategy", "method"]):
            if gm["n_comparison_weeks"].max() <= 0:
                continue
            ax.plot(gm["issue_sequence"], gm["n_comparison_weeks"], lw=1, color=S.STRATEGY[s], alpha=0.6,
                    label=f"{s} {m}")
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "numéro d'émission dans l'année",
                 "semaines comparables (moyenne par unité)")
    S.suptitle(fig, "Nombre de semaines comparables utilisées à chaque émission",
               "B : fenêtre de correction ; C : fenêtre de l'anomalie récente ; moyenne sur unités et années")
    w.fig(fig, "semaines_comparaison", "Nombre moyen de semaines comparables (réel apparié disponible) utilisées "
          "par chaque variante à chaque émission.")
    t = g.groupby(["approach", "strategy", "method"])["n_comparison_weeks"].agg(["mean", "min", "max"]).reset_index()
    w.table(t, "Semaines comparables utilisées par variante (moyenne, minimum, maximum sur les émissions)",
            "semaines_comparaison", index_columns=3)
    w.p("Différences entre A, B et C : " + "; ".join([
        "A n'utilise que l'historique antérieur à l'année cible (une seule émission)",
        f"B réutilise A ({ev.base_b}) et ne lit que des semaines complètes de l'année cible, appariées sur les "
        "cellules observées (usage `" + w.an.art.weekly.usage.corrections + "`)",
        "C réajuste le modèle sur l'historique enrichi des semaines de l'année cible disponibles à l'émission"]) + ".")
