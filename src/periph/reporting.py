"""Rapport de synthèse d'une exécution (Markdown), construit à partir des artefacts existants.

Un seul rapport par exécution, court : effectifs et qualité, topologie, sélection, interruptions,
reconstruction, voisinage spatial, performances. Les tables détaillées restent dans les CSV.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from periph.run_context import RunContext


def markdown_table(df: pd.DataFrame, floatfmt: str = "{:.3f}", max_rows: int = 40) -> str:
    """Table Markdown sans dépendance externe."""
    if df.empty:
        return "_(vide)_"
    df = df.head(max_rows)
    def fmt(v) -> str:
        if isinstance(v, float):
            return "" if pd.isna(v) else floatfmt.format(v)
        return str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def _dict_table(d: dict) -> str:
    return markdown_table(pd.DataFrame({"indicateur": list(d), "valeur": [str(v) for v in d.values()]}))


def write_run_report(ctx: RunContext) -> Path:
    p, o = ctx.processed, ctx.outputs
    parts = [f"# Rapport d'exécution {ctx.run_id}", "",
             "Document généré automatiquement. Configuration : `config.yaml` ; métadonnées : `run_metadata.json`.", ""]

    def section(title: str, body: str) -> None:
        parts.extend([f"## {title}", "", body, ""])

    if p.exists("quality/ingest_counts.json"):
        section("Effectifs et exclusions", _dict_table(p.read_json("quality/ingest_counts.json")))
    if p.exists("quality/exclusions_by_reason.csv"):
        section("Motifs d'exclusion", markdown_table(p.read_csv("quality/exclusions_by_reason.csv")))
    if p.exists("topology/summary.json"):
        section("Topologie", _dict_table(p.read_json("topology/summary.json")))
    if p.exists("segments_selection.csv"):
        sel = p.read_csv("segments_selection.csv")
        body = markdown_table(sel.groupby(["direction", "reason"]).size().rename("n").reset_index())
        section("Sélection des tronçons (période de préparation)", body)
    if p.exists("quality/gaps_summary.csv"):
        section("Interruptions", markdown_table(p.read_csv("quality/gaps_summary.csv")))
    if p.exists("reconstruction/summary.json"):
        section("Reconstruction (cellules par origine)", _dict_table(p.read_json("reconstruction/summary.json")))
    if p.exists("reconstruction/evaluation.csv"):
        ev = p.read_csv("reconstruction/evaluation.csv")
        ev = ev[ev["scope"] == "all_positions"].pivot_table(index="gap_length_h", columns="method", values="mae")
        section("Reconstruction : MAE par masquage (points de k)", markdown_table(ev.reset_index()))
    if p.exists("spatial/neighbour_depth.json"):
        section("Voisinage spatial", _dict_table(p.read_json("spatial/neighbour_depth.json")))
    if o.exists("cv/metrics_overall.csv"):
        m = o.read_csv("cv/metrics_overall.csv")
        cols = [c for c in ["scenario", "fold", "model", "n", "mae", "rmse", "bias", "r2", "skill_mae"] if c in m]
        section("Validation chronologique (ensemble commun de lignes)", markdown_table(m[cols]))
    if p.exists("weekly/usable_week_share_by_year.csv"):
        section("Prévision hebdomadaire : part de semaines utilisables", markdown_table(
            p.read_csv("weekly/usable_week_share_by_year.csv")))
    if o.exists("weekly/metrics/weekly_overall.csv"):
        m = o.read_csv("weekly/metrics/weekly_overall.csv")
        m = m[m["target_iso_year"].astype(str) == "all"]
        cols = ["approach", "strategy", "method", "n", "mae", "rmse", "bias", "mae_reference", "skill_mae"]
        section("Prévision hebdomadaire : erreurs appariées (toutes années de validation)",
                markdown_table(m[cols].sort_values(["approach", "strategy", "mae"]), max_rows=80))
    if o.exists("weekly/metrics/cells.csv"):
        c = o.read_csv("weekly/metrics/cells.csv")
        c = c[(c["breakdown"] == "overall") & (c["granularity"] == "hour")]
        piv = c.pivot_table(index=["approach", "strategy", "method"], columns="horizon_group", values="mae")
        section("Maille horaire par tronçon : MAE par groupe d'horizon (cellules communes ; oracle = "
                "erreur de désagrégation seule)", markdown_table(piv.reset_index(), max_rows=80))
    if o.exists("weekly/coherence_checks.csv"):
        section("Cohérence des niveaux (prévision de référence)",
                markdown_table(o.read_csv("weekly/coherence_checks.csv"), floatfmt="{:.2e}"))
    parts.append("Les cibles reconstruites sont exclues de toutes les métriques.")
    return o.write_text("report.md", "\n".join(parts))
