"""12 — Analyse spatiale : parts spatiales, erreurs par tronçon, cercle contre tronçon sur des cellules identiques.

Approche cercle : un niveau par sens réparti sur les tronçons par des parts spatiales figées. Approche tronçon :
un niveau par tronçon. Sur les mailles fines, les deux approches sont évaluées sur le même ensemble de cellules
(commun à toutes les prévisions du groupe d'horizon, toutes approches confondues).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.run_analysis.plots import period_text, ring_diagram
from periph.run_analysis.sections import _common as C


def build(w) -> None:
    an = w.an
    per = period_text(an)
    _shares(w)
    if an.cells is None:
        w.unavailable("erreurs spatiales", "facteurs de forme non reconstruits")
        return
    _ring_vs_segment(w, per)
    _per_segment(w, per)


def _shares(w) -> None:
    an = w.an
    w.heading("Parts spatiales de l'approche cercle")
    rows = []
    for y in an.ev.years:
        s = an.art.csv(f"weekly/{y}/ring/spatial_share_stability.csv")
        if s is not None:
            rows.append(s.assign(year=y))
    if not rows:
        w.unavailable("parts spatiales", "spatial_share_stability.csv absents (approche cercle non simulée ?)")
        return
    s = pd.concat(rows, ignore_index=True)
    t = s.groupby("year").agg(tronçons=("iu_ac", "nunique"), part_moyenne=("mean_of_periods", "mean"),
                              part_min=("mean_of_periods", "min"), part_max=("mean_of_periods", "max"),
                              cv_median=("cv_between_periods", "median"), cv_max=("cv_between_periods", "max")).reset_index()
    w.p("La part spatiale d'un tronçon est le rapport entre son k et le k moyen de son cercle ; une part de 1,2 signifie "
        "un tronçon 20 % plus occupé que la moyenne du sens.")
    w.table(t, "Parts spatiales : distribution et stabilité entre périodes d'estimation", "parts_spatiales",
            formats={"tronçons": "int", "cv_median": "pct", "cv_max": "pct"}, index_columns=1,
            sources=[f"weekly/{y}/ring/spatial_share_stability.csv" for y in an.ev.years])
    seg = an.art.p_parquet("topology/segments.parquet", columns=["iu_ac", "direction", "position", "ring_size"])
    if seg is not None:
        y = max(an.ev.years)
        f = seg.merge(s[s["year"] == y][["iu_ac", "mean_of_periods", "cv_between_periods"]], on="iu_ac", how="left")
        fig, axes = S.figure(1, 2, height=3.6)
        ring_diagram(axes[0, 0], f, "mean_of_periods", "part spatiale (k tronçon / k cercle)", center=1.0,
                     cmap=S.CMAP_DIV)
        axes[0, 0].set_title("Part spatiale", loc="left")
        ring_diagram(axes[0, 1], f.assign(cv=100 * f["cv_between_periods"]), "cv",
                     "CV entre périodes (%)")
        axes[0, 1].set_title("Instabilité de la part", loc="left")
        S.suptitle(fig, f"Parts spatiales par tronçon — modèle de {y}", "représentation topologique (ordre des tronçons), "
                   "gris : tronçon hors sélection")
        w.fig(fig, "parts_spatiales_anneau", "Parts spatiales et leur instabilité, par tronçon, sur l'anneau.")


def _ring_vs_segment(w, per) -> None:
    an = w.an
    g = C.compare_group(an)
    w.heading("Cercle contre tronçon sur des cellules identiques")
    rows = []
    for gran in ("hour", "day", "segweek"):
        f = C.fine(an, gran, "overall", g, by_year=True)
        rows.append(f.assign(granularity=gran))
    t = pd.concat(rows, ignore_index=True)
    p = t.pivot_table(index=["granularity", "target_iso_year", "strategy", "method"], columns="approach",
                      values="mae").reset_index()
    if {"ring", "segment"} <= set(p.columns):
        p["écart tronçon − cercle"] = p["segment"] - p["ring"]
        p["n cellules"] = p.merge(t[t["approach"] == "segment"], on=["granularity", "target_iso_year", "strategy",
                                                                     "method"], how="left")["n"].to_numpy()
    p["_g"] = p["granularity"].map({"hour": 0, "day": 1, "segweek": 2})
    p = p.sort_values(["_g", "target_iso_year", "strategy", "method"]).drop(columns="_g")
    w.table(p, f"MAE des approches cercle et tronçon sur les mêmes cellules (groupe d'horizon {g} ; maille horaire, "
            "journalière, hebdomadaire par tronçon)", "cercle_vs_troncon", formats={"n cellules": "int"},
            index_columns=4)
    if "écart tronçon − cercle" in p:
        d = p[p["granularity"] == "hour"]
        better = int((d["écart tronçon − cercle"] < 0).sum())
        an.findings["segment_better_hourly"] = (better, len(d))
        w.p(f"À la maille horaire, l'approche tronçon est plus précise que l'approche cercle pour {better} des {len(d)} "
            "couples (année, prévision) comparés. Les oracles mesurent l'effet des seuls facteurs de forme : "
            "`weekly_actual` cercle répartit le niveau réel du sens par des parts spatiales, tandis que "
            "`weekly_actual` tronçon utilise le niveau réel du tronçon.")


def _per_segment(w, per) -> None:
    an = w.an
    g = C.compare_group(an)
    w.heading("Erreurs par tronçon")
    f = C.fine(an, "segweek", "segment", g)
    f = f.rename(columns={"group": "iu_ac"})
    f["iu_ac"] = pd.to_numeric(f["iu_ac"], errors="coerce").astype("Int64")
    w.csv(f, "erreurs_par_troncon")
    seg = an.art.p_parquet("topology/segments.parquet", columns=["iu_ac", "libelle", "direction", "position",
                                                                 "ring_size"])
    pol = an.art.parquet("weekly/coverage/unit_weeks_policy.parquet",
                         columns=["approach", "unit_id", "iso_year", "reconstructed_cell_share", "admissible"])
    if seg is None:
        w.unavailable("cartes d'erreur par tronçon", "topology/segments.parquet absent")
        return
    seg = seg.astype({"iu_ac": "Int64"})
    lab_a = f"A {an.ev.base_b}"
    best_b = [l for l in C.order_labels(f["label"]) if l.startswith("B")]
    labs = [lab_a] + best_b[:1]
    fig, axes = S.figure(len(labs), 2, height=3.4 * len(labs))
    for i, lab in enumerate(labs):
        for j, (col, cb, cmap, center) in enumerate((("mae", "MAE hebdomadaire (points)", S.CMAP_SEQ, None),
                                                     ("bias", "biais (points)", S.CMAP_DIV, 0.0))):
            ff = seg.merge(f[(f["approach"] == "segment") & (f["label"] == lab)][["iu_ac", col]], on="iu_ac",
                           how="left")
            lim = f[(f["approach"] == "segment") & f["label"].isin(labs)][col]
            ring_diagram(axes[i, j], ff, col, cb, cmap=cmap, center=center, vmin=float(lim.min()),
                         vmax=float(lim.max()))
            axes[i, j].set_title(f"{lab} — {'MAE' if col == 'mae' else 'biais'}", loc="left")
    S.suptitle(fig, "Erreur hebdomadaire par tronçon (approche tronçon)",
               per + f" ; groupe d'horizon {g} ; échelle de couleur commune par colonne")
    w.fig(fig, "erreurs_anneau", "MAE et biais hebdomadaires de chaque tronçon, représentés sur l'anneau.")
    w.attach("erreurs_par_troncon.csv")
    t = f[(f["approach"] == "segment") & (f["label"] == lab_a)].merge(seg[["iu_ac", "libelle", "direction"]],
                                                                      on="iu_ac", how="left")
    if pol is not None:
        q = pol[pol["approach"] == "segment"].astype({"unit_id": str})
        q = q[q["iso_year"].isin(an.ev.years)].groupby("unit_id").agg(
            part_reconstruite=("reconstructed_cell_share", "mean"), part_admissible=("admissible", "mean")).reset_index()
        q["iu_ac"] = pd.to_numeric(q["unit_id"], errors="coerce").astype("Int64")
        t = t.merge(q.drop(columns="unit_id"), on="iu_ac", how="left")
    cols = ["iu_ac", "libelle", "direction", "n", "mae", "bias"] + [c for c in ("part_reconstruite", "part_admissible")
                                                                    if c in t]
    w.table(t.sort_values("mae", ascending=False)[cols].head(15),
            f"Les quinze tronçons les moins bien prévus par A `{an.ev.base_b}` (MAE hebdomadaire sur les heures communes)",
            formats={"part_reconstruite": "pct", "part_admissible": "pct", "n": "int", "iu_ac": "str"},
            index_columns=2, source=w.rel(w.dir / "erreurs_par_troncon.csv"))
    if "part_reconstruite" in t:
        fig, axes = S.figure(1, 2, height=3.2)
        for ax, col, xl in ((axes[0, 0], "part_reconstruite", "part moyenne de cellules reconstruites"),
                            (axes[0, 1], "part_admissible", "part de semaines admissibles")):
            for d, gd in t.groupby("direction"):
                ax.scatter(gd[col], gd["mae"], s=10, color=S.DIRECTION.get(d, "#777777"), label=f"sens {d}")
            ok = t[[col, "mae"]].dropna()
            if len(ok) > 2 and ok[col].std() > 0 and ok["mae"].std() > 0:
                r = np.corrcoef(ok[col], ok["mae"])[0, 1]
                ax.text(0.02, 0.95, f"r = {r:.2f}", transform=ax.transAxes, va="top", fontsize=7)
            S.labels(ax, "", xl, "MAE hebdomadaire (points)")
        S.suptitle(fig, f"Qualité des données et erreur de A `{an.ev.base_b}` par tronçon",
                   per + " ; corrélation descriptive, pas un lien causal")
        S.legend_below(fig, axes, ncol=2)
        w.fig(fig, "qualite_vs_erreur", "Erreur par tronçon en fonction de la part reconstruite et de la part de "
              "semaines admissibles.", legend_rows=1)
