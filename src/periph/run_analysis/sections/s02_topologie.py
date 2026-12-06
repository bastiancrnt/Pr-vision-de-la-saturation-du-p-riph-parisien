"""02 — Topologie des anneaux, sélection des tronçons, voisinages et corrélations spatiales."""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.report.document import pct
from periph.run_analysis.plots import heatmap, ring_diagram

REASON_FR = {"coverage_ok": "sélectionné (couverture suffisante)", "coverage_below_threshold": "couverture insuffisante",
             "no_valid_in_fit_period": "aucune observation valide (préparation)", "listed": "liste explicite",
             "not_listed": "hors liste explicite"}


def build(w) -> None:
    an, art = w.an, w.an.art
    seg = art.p_parquet("topology/segments.parquet")
    sel = art.p_parquet("segments_selection.parquet")
    if seg is None or sel is None:
        w.unavailable("topologie et sélection", "artefacts topology/segments.parquet ou segments_selection.parquet absents")
        return
    topo = art.p_json("topology/summary.json") or {}
    w.p("Les deux anneaux (périphérique intérieur PI, extérieur PE) sont reconstruits à partir des arcs : chaque "
        "tronçon a un tronçon amont et un tronçon aval et la position 0 est fixée arbitrairement. Les représentations "
        "ci-dessous sont **topologiques** (ordre amont → aval, angles uniformes), pas géographiques : les coordonnées "
        "des tronçons ne sont pas utilisées par le pipeline.")
    w.heading("Structure des deux anneaux et sélection")
    sel["reason_fr"] = sel["reason"].map(REASON_FR).fillna(sel["reason"])
    t = sel.groupby(["direction", "reason_fr"]).size().rename("tronçons").reset_index()
    t["part de l'anneau"] = t["tronçons"] / t.groupby("direction")["tronçons"].transform("sum")
    w.table(t, f"Tronçons par anneau et motif de sélection (seuil de couverture "
            f"{art.settings.selection.min_valid_coverage:g} sur la période de préparation ; anneaux fermés : "
            f"PI {topo.get('ring_PI_closed')}, PE {topo.get('ring_PE_closed')})", "selection_par_motif",
            formats={"part de l'anneau": "pct"}, index_columns=2)
    n_sel = int(sel["selected"].sum())
    an.findings["n_segments_selected"] = n_sel
    an.findings["n_segments_total"] = len(sel)
    cats = {v: c for v, c in zip(sorted(sel["reason_fr"].unique()), ["#e67700", "#c92a2a", "#2b8a3e", "#5f3dc4", "#868e96"])}
    cats = {k: ("#2b8a3e" if k.startswith("sélectionné") else v) for k, v in cats.items()}
    fig, axes = S.figure(1, 2, height=3.8, width=S.FULL_WIDTH)
    ring_diagram(axes[0, 0], sel, "reason_fr", "", categorical=cats)
    axes[0, 0].set_title("Sélection des tronçons", loc="left")
    ring_diagram(axes[0, 1], sel.assign(cov=100 * sel["valid_coverage"]), "cov", "couverture valide (%)")
    axes[0, 1].set_title("Couverture valide (préparation)", loc="left")
    S.suptitle(fig, "Représentation topologique des anneaux PI et PE",
               f"{len(sel)} tronçons, {n_sel} sélectionnés ; couverture sur la période de préparation")
    w.fig(fig, "anneaux_selection", "Anneaux PI (intérieur) et PE (extérieur) : motif de sélection (gauche) et "
          "couverture valide de la période de préparation (droite), dans l'ordre topologique.")
    fig, axes = S.figure(2, 1, height=4.6)
    thr = art.settings.selection.min_valid_coverage
    for ax, (d, g) in zip(axes[:, 0], sel.sort_values("position").groupby("direction")):
        colors = np.where(g["selected"], S.DIRECTION.get(d, "#444444"), "#c92a2a")
        ax.bar(g["position"], 100 * g["valid_coverage"], color=colors, width=0.9)
        ax.axhline(100 * thr, color="#333333", ls=":", lw=1)
        S.labels(ax, f"Sens {d} (rouge : non sélectionné)", "position sur l'anneau", "couverture valide (%)")
        ax.set_ylim(0, 105)
    S.suptitle(fig, "Couverture historique individuelle des tronçons", f"période de préparation ; seuil {thr:g}")
    w.fig(fig, "couverture_individuelle", "Couverture valide de chaque tronçon sur la période de préparation, "
          "dans l'ordre topologique ; trait pointillé : seuil de sélection.")
    excl = sel[~sel["selected"]][["direction", "position", "iu_ac", "libelle", "reason_fr", "valid_coverage",
                                  "n_valid", "n_hours"]].sort_values(["direction", "position"])
    w.table(excl, "Tronçons exclus et motifs (intégral)", "troncons_exclus", formats={"valid_coverage": "pct"},
            index_columns=2)
    w.table(sel.sort_values(["direction", "position"])[["direction", "position", "iu_ac", "libelle", "selected",
                                                         "valid_coverage", "valid_coverage_open", "n_closed"]],
            "Liste complète des tronçons, sélection et couverture (préparation)", "troncons_liste",
            formats={"valid_coverage": "pct", "valid_coverage_open": "pct"}, index_columns=2)
    _availability(w, sel)
    _neighbours(w)


def _availability(w, sel: pd.DataFrame) -> None:
    art = w.an.art
    sw = art.p_parquet("weekly_reconstruction/segment_weeks.parquet",
                       columns=["unit_id", "direction", "iso_year", "week_start", "admissible", "raw_coverage", "truncated"])
    w.heading("Zones présentant des problèmes de disponibilité")
    if sw is None:
        w.unavailable("disponibilité hebdomadaire par tronçon", "weekly_reconstruction/segment_weeks.parquet absent")
        return
    sw = sw[~sw["truncated"]].astype({"unit_id": str})
    pos = sel.assign(unit_id=sel["iu_ac"].astype(str))[["unit_id", "position"]]
    sw = sw.merge(pos, on="unit_id", how="left")
    fig, axes = S.figure(2, 1, height=7.0)
    for ax, (d, g) in zip(axes[:, 0], sw.groupby("direction")):
        piv = g.pivot_table(index="position", columns="week_start", values="raw_coverage")
        weeks = pd.DatetimeIndex(piv.columns)
        step = max(1, len(weeks) // 12)
        heatmap(ax, 100 * piv.to_numpy(), [f"{x:%Y-%m}" for x in weeks], piv.index, "cellules observées (%)",
                vmin=0, vmax=100, xstep=step, ystep=max(1, len(piv) // 12))
        for lab in ax.get_xticklabels():
            lab.set_rotation(45)
        S.labels(ax, f"Sens {d}", "semaine ISO (début)", "position du tronçon")
    S.suptitle(fig, "Disponibilité hebdomadaire des tronçons sélectionnés",
               "part des cellules (tronçon × heure) observées dans la semaine ; toutes années de développement")
    w.fig(fig, "disponibilite_semaines_troncons", "Couverture brute hebdomadaire de chaque tronçon sélectionné "
          "(ordre topologique × temps) : les bandes sombres verticales sont des pannes simultanées, les bandes "
          "horizontales des tronçons durablement indisponibles.")
    by = sw.groupby(["direction", "position", "unit_id"]).agg(semaines=("admissible", "size"),
                                                              admissibles=("admissible", "mean"),
                                                              couverture=("raw_coverage", "mean")).reset_index()
    worst = by.sort_values("admissibles").head(15)
    w.table(worst, "Tronçons sélectionnés les moins disponibles (part de semaines admissibles, couverture brute "
            "moyenne ; 15 premiers)", "troncons_moins_disponibles", formats={"admissibles": "pct", "couverture": "pct"},
            sources=["data/processed/weekly_reconstruction/segment_weeks.parquet"], index_columns=2)
    w.csv(by, "disponibilite_par_troncon")
    w.attach("disponibilite_par_troncon.csv")


def _neighbours(w) -> None:
    art, an = w.an.art, w.an
    w.heading("Voisinages spatiaux et corrélations")
    nd = art.p_json("spatial/neighbour_depth.json") or {}
    rec = art.weekly.adaptive_reconstruction.spatial
    prov = an.findings.get("provenance")
    status = ""
    if prov is not None and len(prov):
        r = prov[prov["step"] == "spatial_analysis"]
        status = r["status"].iloc[0] if len(r) else ""
    w.kv({"profondeur suggérée par l'analyse des corrélations (préparation)": nd.get("suggested_depth"),
          "seuil de corrélation résiduelle de la suggestion": nd.get("threshold"),
          "profondeur configurée pour les variables spatiales horaires (D14, scénarios en pause)": nd.get("configured_depth"),
          "profondeur utilisée par la reconstruction adaptative (D24)": rec.depth,
          "pondération des voisins (reconstruction adaptative)": rec.weighting,
          "voisins observés exigés": rec.min_available_neighbours,
          "points communs minimaux par coefficient": rec.min_fit_points,
          "provenance de l'analyse des corrélations": status or "non vérifiée"},
         "Voisinages spatiaux : paramètres et suggestion de l'analyse des corrélations", key="Paramètre")
    corr = art.p_csv("spatial/correlation_by_distance_and_lag.csv")
    if corr is None:
        w.unavailable("corrélations spatiales", "spatial/correlation_by_distance_and_lag.csv absent")
        return
    if status == "différente":
        w.note("Les corrélations spatiales proviennent d'une exécution dont l'empreinte diffère de celle de la "
               "présente configuration : elles sont présentées à titre descriptif et ne valident pas les paramètres.")
    fig, axes = S.figure(1, 2, height=3.3)
    for ax, kind in zip(axes[0], ["raw", "residual"]):
        g = corr[(corr["kind"] == kind) & (corr["lag_h"] == 0)]
        for d, gd in g.groupby("direction"):
            gd = gd.sort_values("signed_distance")
            ax.plot(gd["signed_distance"], gd["median"], marker="o", ms=3, color=S.DIRECTION.get(d), label=f"sens {d}")
            ax.fill_between(gd["signed_distance"], gd["p10"], gd["p90"], color=S.DIRECTION.get(d), alpha=0.12)
        if nd.get("threshold") is not None and kind == "residual":
            ax.axhline(nd["threshold"], color="#c92a2a", ls=":", lw=1)
        S.labels(ax, "Brute (k)" if kind == "raw" else "Résiduelle (écart au profil)",
                 "distance topologique signée (tronçons ; < 0 amont)", "corrélation (médiane, P10–P90)")
    S.suptitle(fig, "Corrélation entre tronçons selon la distance topologique", "décalage 0 h ; période de préparation")
    S.legend_below(fig, axes)
    w.fig(fig, "correlation_distance", "Corrélation des séries de k (gauche) et des résidus au profil habituel "
          "(droite) entre un tronçon et ses voisins, selon la distance topologique.", legend_rows=1)
    lag = corr[(corr["kind"] == "residual") & (corr["signed_distance"].abs() <= 3)]
    piv = lag.pivot_table(index="signed_distance", columns="lag_h", values="median")
    w.table(piv.reset_index(), "Corrélation résiduelle médiane selon la distance (|d| ≤ 3) et le décalage temporel "
            "(heures)", sources=["data/processed/spatial/correlation_by_distance_and_lag.csv"])
    nb = art.p_parquet("topology/neighbours.parquet")
    if nb is not None:
        t = nb.assign(d=nb["signed_distance"].abs()).groupby(["direction", "d"]).size().unstack(0)
        w.table(t.reset_index().rename(columns={"d": "distance topologique"}).head(12),
                "Nombre de couples (tronçon, voisin) par distance topologique", sources=[
                    "data/processed/topology/neighbours.parquet"], synthesis="distances 0 à 11 ; tableau complet dans "
                                                                         "le fichier source")
