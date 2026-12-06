"""13 — Analyse approfondie des erreurs : distributions, quantiles, contextes, qualité des données, biais, cas atypiques.

Maille hebdomadaire : prévisions émises du périmètre commun (A répétée à chaque émission, comme en section 8).
Mailles fines : quantiles et histogrammes calculés sur les cellules communes du groupe d'horizon.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.run_analysis import stats as st
from periph.run_analysis.cells import EDGES
from periph.run_analysis.plots import period_text
from periph.run_analysis.sections import _common as C

SEASON = {12: "hiver", 1: "hiver", 2: "hiver", 3: "printemps", 4: "printemps", 5: "printemps", 6: "été", 7: "été",
          8: "été", 9: "automne", 10: "automne", 11: "automne"}


def _weekly(an, ap: str) -> pd.DataFrame:
    """Erreurs hebdomadaires des prévisions illustrées, avec contexte (une ligne par prévision émise)."""
    ev = an.ev
    disp = C.display(an)
    cols = ["direction", "target_start", "target_iso_year", "month", "vacation_week_category", "congestion_class",
            "reconstructed_cell_share", "n_holidays", "unit_id"]
    cols = [c for c in cols if c in ev.targets.columns]
    parts = []
    for s in ("B", "C"):
        meths = [m for m in disp[s] if m == an.findings.get(f"{s}_best_{ap}", (None,))[0]]
        if not meths:
            continue
        f = ev.load(ap, s, columns=["method", "tkey", "horizon_weeks", "issue_sequence", "err"], methods=meths,
                    target_cols=cols, a_errors=disp["A"])
        parts.append(f.assign(label=f"{s} {meths[0]}"))
    if not parts:
        return pd.DataFrame()
    f = pd.concat(parts, ignore_index=True)
    a = f.drop_duplicates(["tkey", "horizon_weeks", "issue_sequence"])
    out = [f[["label", "err", "tkey"] + cols]]
    for m in disp["A"]:
        out.append(a.assign(label=f"A {m}", err=a[f"errA_{m}"])[["label", "err", "tkey"] + cols])
    return pd.concat(out, ignore_index=True)


def build(w) -> None:
    an = w.an
    per = period_text(an)
    frames = {ap: _weekly(an, ap) for ap in an.ev.approaches}
    frames = {k: v for k, v in frames.items() if not v.empty}
    if not frames:
        w.unavailable("analyse des erreurs", "aucune prévision B / C comparable")
        return
    _distribution(w, frames, per)
    _contexts(w, frames, per)
    _quality(w, frames, per)
    _bias(w, frames, per)
    _fine_quantiles(w, per)
    _atypical(w, frames)


def _distribution(w, frames, per) -> None:
    w.heading("Distribution des erreurs hebdomadaires")
    rows = [st.metrics(f, ["label"]).assign(approach=ap) for ap, f in frames.items()]
    t = pd.concat(rows, ignore_index=True)
    w.table(t[["approach", "label", "n", "mae", "rmse", "bias", "std", "median_ae", "p90_ae", "p95_ae"]],
            "Erreur hebdomadaire : moyenne, dispersion et quantiles de l'erreur absolue (prévisions émises du "
            "périmètre commun)", "distribution_hebdomadaire", formats={"n": "int"}, index_columns=2)
    fig, axes = S.figure(1, len(frames), height=3.3, sharey=True)
    for ax, (ap, f) in zip(axes[0], frames.items()):
        cols = C.colors(f["label"])
        lim = float(np.nanquantile(f["err"].abs(), 0.995)) or 1.0
        bins = np.linspace(-lim, lim, 70)
        for lab in C.order_labels(f["label"]):
            ax.hist(f.loc[f["label"] == lab, "err"].clip(-lim, lim), bins=bins, density=True, histtype="step",
                    color=cols[lab], lw=1.1, label=lab)
        ax.axvline(0, color="#333333", lw=0.7)
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)}", "erreur hebdomadaire (prévision − réel, points)",
                 "densité")
    S.suptitle(fig, "Distribution des erreurs hebdomadaires", per + " ; valeurs extrêmes ramenées au quantile 99,5 %")
    S.legend_below(fig, axes, ncol=4)
    w.fig(fig, "histogramme_hebdomadaire", "Histogrammes des erreurs hebdomadaires des prévisions illustrées.",
          legend_rows=1)


def _contexts(w, frames, per) -> None:
    w.heading("Erreurs selon le contexte : congestion, saison, calendrier, année")
    rows = []
    for ap, f in frames.items():
        f = f.assign(saison=f["month"].map(SEASON), férié=np.where(f["n_holidays"] > 0, "avec férié", "sans férié"))
        for dim in ("congestion_class", "saison", "vacation_week_category", "férié", "target_iso_year", "direction"):
            m = st.metrics(f, ["label", dim], quantiles=False).rename(columns={dim: "modalité"})
            rows.append(m.assign(approach=ap, dimension=dim))
    t = pd.concat(rows, ignore_index=True)
    t["modalité"] = t["modalité"].astype(str)
    w.csv(t, "erreurs_contexte")
    p = t.pivot_table(index=["approach", "dimension", "modalité"], columns="label", values="mae").reset_index()
    n = t.groupby(["approach", "dimension", "modalité"])["n"].max().reset_index()
    p = p.merge(n, on=["approach", "dimension", "modalité"])
    w.table(p, "MAE hebdomadaire par contexte (colonnes : prévisions ; n : effectif maximal des prévisions)",
            index_columns=3, formats={"n": "int"}, source=w.rel(w.dir / "erreurs_contexte.csv"),
            synthesis="MAE et effectifs ; RMSE et biais dans le CSV")
    ap = "segment" if "segment" in frames else next(iter(frames))
    tt = t[(t["approach"] == ap) & t["dimension"].isin(["congestion_class", "saison", "vacation_week_category"])]
    dims = ["congestion_class", "saison", "vacation_week_category"]
    titles = {"congestion_class": "classe de congestion du réel", "saison": "saison de la cible",
              "vacation_week_category": "catégorie de semaine"}
    fig, axes = S.figure(1, 3, height=3.6)
    for ax, d in zip(axes[0], dims):
        g = tt[tt["dimension"] == d]
        cats = list(dict.fromkeys(g["modalité"]))
        labs = C.order_labels(g["label"])
        cols = C.colors(labs)
        x = np.arange(len(cats))
        wd = 0.8 / max(len(labs), 1)
        for i, lab in enumerate(labs):
            v = g[g["label"] == lab].set_index("modalité").reindex(cats)["mae"]
            ax.bar(x - 0.4 + wd * (i + 0.5), v, wd * 0.92, color=cols[lab], label=lab)
        ax.set_xticks(x, cats, rotation=35, ha="right")
        S.labels(ax, titles[d], "", "MAE (points)")
    S.suptitle(fig, f"MAE hebdomadaire selon le contexte — approche {S.APPROACH_LABEL.get(ap, ap)}", per)
    S.legend_below(fig, axes, ncol=4)
    w.fig(fig, "mae_contexte", "MAE hebdomadaire selon la congestion, la saison et la catégorie de semaine.",
          legend_rows=1)
    w.attach("erreurs_contexte.csv")


def _quality(w, frames, per) -> None:
    w.heading("Erreurs selon la qualité des données de la cible")
    rows = []
    for ap, f in frames.items():
        if "reconstructed_cell_share" not in f or f["reconstructed_cell_share"].isna().all():
            continue
        b = pd.cut(f["reconstructed_cell_share"].fillna(0), [-1e-9, 0, 0.05, 0.1, 0.2, 1.0],
                   labels=["0 %", "0-5 %", "5-10 %", "10-20 %", "> 20 %"])
        rows.append(st.metrics(f.assign(part=b), ["label", "part"], quantiles=False).assign(approach=ap))
    if not rows:
        w.unavailable("erreurs selon la qualité", "part reconstruite non disponible")
        return
    t = pd.concat(rows, ignore_index=True)
    t["part"] = t["part"].astype(str)
    w.p("Le réel servant à l'évaluation n'utilise que les heures observées ; la part de cellules reconstruites de la "
        "semaine cible indique seulement qu'il manquait des observations cette semaine-là.")
    w.table(t[["approach", "label", "part", "n", "mae", "bias"]], "MAE hebdomadaire selon la part de cellules "
            "reconstruites de la semaine cible", "erreurs_qualite", formats={"n": "int"}, index_columns=3)


def _bias(w, frames, per) -> None:
    w.heading("Biais systématiques")
    rows = []
    for ap, f in frames.items():
        rows.append(f.groupby(["label", "month", "direction"], observed=True)["err"].agg(["mean", "size"])
                    .reset_index().assign(approach=ap))
    t = pd.concat(rows, ignore_index=True).rename(columns={"mean": "biais", "size": "n"})
    w.csv(t, "biais_mois_sens")
    fig, axes = S.figure(len(frames), 2, height=3.0 * len(frames) + 0.5, sharey=True)
    for i, (ap, g) in enumerate(t.groupby("approach")):
        for j, d in enumerate(["PI", "PE"]):
            ax = axes[i, j]
            gd = g[g["direction"] == d]
            cols = C.colors(gd["label"])
            for lab in C.order_labels(gd["label"]):
                gl = gd[gd["label"] == lab].sort_values("month")
                ax.plot(gl["month"], gl["biais"], marker=".", color=cols[lab], lw=1.1, label=lab)
            ax.axhline(0, color="#333333", lw=0.7)
            ax.set_xticks(range(1, 13))
            S.labels(ax, f"{S.APPROACH_LABEL.get(ap, ap)} — sens {d}", "mois de la cible", "biais moyen (points)")
    S.suptitle(fig, "Biais moyen (prévision − réel) par mois et par sens", per)
    S.legend_below(fig, axes, ncol=4)
    w.fig(fig, "biais_mois", "Biais hebdomadaire moyen par mois de la cible et par sens.", legend_rows=1)
    w.attach("biais_mois_sens.csv")
    persist = t.groupby(["approach", "label", "direction"]).apply(
        lambda g: pd.Series({"mois biais > 0": int((g["biais"] > 0).sum()), "mois biais < 0": int((g["biais"] < 0).sum()),
                             "biais moyen": np.average(g["biais"], weights=g["n"])}), include_groups=False).reset_index()
    w.table(persist, "Persistance du signe du biais (nombre de mois de biais positif / négatif)",
            formats={"mois biais > 0": "int", "mois biais < 0": "int"}, index_columns=3,
            source=w.rel(w.dir / "biais_mois_sens.csv"))


def _fine_quantiles(w, per) -> None:
    an = w.an
    if an.cells is None or an.cells.quant is None or an.cells.quant.empty:
        w.unavailable("quantiles des mailles fines", "métriques des mailles fines non calculées")
        return
    w.heading("Quantiles et distributions des erreurs horaires et journalières")
    g = C.compare_group(an)
    q = an.cells.quant
    disp = C.display(an)
    q = q[(q["horizon_group"] == g) & (q["strategy"].eq("oracle") | q.apply(
        lambda r: r["method"] in disp.get(r["strategy"], []), axis=1))].copy()
    q["label"] = q["strategy"] + " " + q["method"].astype(str)
    t = q[["granularity", "target_iso_year", "approach", "label", "n", "mae", "bias", "std", "median_ae", "p90_ae",
           "p95_ae"]].copy()
    t["_g"] = t["granularity"].map({"hour": 0, "day": 1, "segweek": 2})
    t = t.sort_values(["_g", "target_iso_year", "approach", "label"]).drop(columns="_g")
    w.table(t, f"Quantiles de l'erreur absolue sur les mailles fines (groupe d'horizon {g}, cellules communes)",
            "quantiles_mailles_fines", formats={"n": "int"}, index_columns=4)
    centers = (EDGES[:-1] + EDGES[1:]) / 2
    fig, axes = S.figure(1, 2, height=3.2, sharey=True)
    for ax, gran in zip(axes[0], ["hour", "day"]):
        gg = q[(q["granularity"] == gran) & (q["approach"] == "segment")]
        cols = C.colors(gg["label"])
        for lab in C.order_labels(gg["label"]):
            h = np.sum(np.stack([np.asarray(x) for x in gg.loc[gg["label"] == lab, "hist"]]), axis=0)
            ax.plot(centers, h / h.sum() / 0.5, color=cols[lab], lw=1, label=lab,
                    ls=":" if lab.startswith("oracle") else "-")
        ax.set_xlim(-15, 15)
        S.labels(ax, {"hour": "Maille horaire", "day": "Maille journalière"}[gran], "erreur (points)", "densité")
    S.suptitle(fig, "Distribution des erreurs sur les mailles fines (approche tronçon)",
               per + f" ; groupe d'horizon {g} ; années cumulées")
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "distribution_mailles_fines", "Densité des erreurs horaires et journalières (approche tronçon).",
          legend_rows=2)


def _atypical(w, frames) -> None:
    an = w.an
    w.heading("Cas atypiques")
    ap = "segment" if "segment" in frames else next(iter(frames))
    f = frames[ap]
    lab = f"A {an.ev.base_b}"
    a = f[f["label"] == lab].drop_duplicates("tkey")
    top = a.reindex(a["err"].abs().sort_values(ascending=False).index).head(20)
    w.table(top[["unit_id", "direction", "target_start", "vacation_week_category", "n_holidays",
                 "reconstructed_cell_share", "err"]].rename(columns={"err": f"erreur {lab}"}),
            f"Les vingt plus fortes erreurs hebdomadaires de {lab} (approche {S.APPROACH_LABEL.get(ap, ap)}, une ligne "
            "par tronçon-semaine)", "cas_atypiques", formats={"target_start": "date", "reconstructed_cell_share": "pct",
                                                              "n_holidays": "int"}, index_columns=3)
    wk = a.groupby("target_start")["err"].agg(["mean", lambda x: x.abs().mean(), "size"])
    wk.columns = ["biais", "mae", "n"]
    worst = wk.sort_values("mae", ascending=False).head(10).reset_index()
    w.table(worst, f"Les dix semaines cibles les plus mal prévues par {lab} (moyenne sur les tronçons)",
            "semaines_atypiques", formats={"target_start": "date", "n": "int"}, index_columns=1)
    abs_all = a["err"].abs()
    in_worst = a["target_start"].isin(worst["target_start"])
    share_rows = float(in_worst.mean()) if len(a) else np.nan
    share_err = float(abs_all[in_worst].sum() / abs_all.sum()) if abs_all.sum() > 0 else np.nan
    w.p(f"Ces dix semaines représentent {100 * share_rows:.1f} % des tronçons-semaines évalués et {100 * share_err:.1f} % "
        "de l'erreur absolue cumulée de cette prévision. Aucune cause n'est attribuée automatiquement : ces semaines "
        "sont à examiner au regard du calendrier et d'éventuels événements exceptionnels.")
