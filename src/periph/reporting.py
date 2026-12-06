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
        section("Prévision hebdomadaire : part de semaines utilisables (règle historique D19)", markdown_table(
            p.read_csv("weekly/usable_week_share_by_year.csv")))
    _weekly_coverage_sections(o, section)
    _weekly_forecast_sections(o, section)
    parts.append("Les cibles reconstruites sont exclues de toutes les métriques de prévision : la performance de la "
                 "reconstruction (erreur estimée, méthodes) et la performance de la prévision (observations "
                 "réelles appariées) sont présentées dans des parties distinctes.")
    path = o.write_text("report.md", "\n".join(parts))
    _pdf(ctx)
    return path


def _weekly_coverage_sections(o, section) -> None:
    """Partie I : couverture et reconstruction (aucune métrique de prévision)."""
    c = "weekly/coverage/"
    if o.exists(c + "policy_parameters.json"):
        prm = o.read_json(c + "policy_parameters.json")
        flat = {"coverage_policy": prm["coverage_policy"], "target_series": prm["target_series"],
                "adaptive_fit_end": prm.get("adaptive_fit_end"),
                "selection_min_valid_coverage": prm.get("selection_min_valid_coverage")}
        for block in ("adaptive_coverage", "adaptive_reconstruction", "reliability", "usage"):
            for k, v in _flatten(prm.get(block, {})).items():
                flat[f"{block}.{k}"] = v
        section("Couverture et reconstruction : paramètres", _dict_table(flat))
    if o.exists(c + "week_status_by_year.csv"):
        section("Semaines admissibles avant reconstruction, exploitables après, exclues (unités-semaines)",
                markdown_table(o.read_csv(c + "week_status_by_year.csv"), max_rows=60))
    if o.exists(c + "exclusion_reasons_by_year.csv"):
        r = o.read_csv(c + "exclusion_reasons_by_year.csv")
        piv = r.pivot_table(index=["approach", "reason"], columns="iso_year", values="n", fill_value=0)
        section("Motifs d'utilisation et d'exclusion par année", markdown_table(piv.reset_index(), max_rows=60))
    if o.exists(c + "reconstruction_summary.json"):
        section("Reconstruction adaptative : synthèse", _dict_table(o.read_json(c + "reconstruction_summary.json")))
    if o.exists(c + "reconstruction_method_usage.csv"):
        section("Méthodes de reconstruction utilisées par type de trou (cellules ou journées)",
                markdown_table(o.read_csv(c + "reconstruction_method_usage.csv"), max_rows=60))
    if o.exists(c + "training_weights_distribution.csv"):
        section("Distribution des poids d'apprentissage (semaines retenues)",
                markdown_table(o.read_csv(c + "training_weights_distribution.csv")))
    if o.exists(c + "training_set_by_fit.csv"):
        ts = o.read_csv(c + "training_set_by_fit.csv")
        section("Ensembles d'apprentissage effectivement utilisés (A et réentraînements C)",
                markdown_table(ts, max_rows=30))


def _weekly_forecast_sections(o, section) -> None:
    """Partie II : performance de prévision A / B / C (observations réelles seulement)."""
    if o.exists("weekly/metrics/weekly_overall.csv"):
        m = o.read_csv("weekly/metrics/weekly_overall.csv")
        m = m[m["target_iso_year"].astype(str) == "all"]
        cols = [c for c in ["approach", "strategy", "method", "n", "mae", "rmse", "bias", "mae_reference",
                            "skill_mae"] if c in m]
        section("Prévision hebdomadaire : erreurs appariées par approche (toutes années de validation)",
                markdown_table(m[cols].sort_values(["approach", "strategy", "mae"]), max_rows=80))
    if o.exists("weekly/metrics/weekly_by_horizon.csv"):
        h = o.read_csv("weekly/metrics/weekly_by_horizon.csv")
        h = h[h["target_iso_year"].astype(str) == "all"]
        best = h.loc[h.groupby(["approach", "strategy", "horizon_weeks"])["mae"].idxmin()]
        piv = best.pivot_table(index=["approach", "strategy"], columns="horizon_weeks", values="mae")
        section("Maille hebdomadaire : MAE de la meilleure méthode par horizon (semaines)",
                markdown_table(piv.reset_index(), max_rows=40))
    if o.exists("weekly/metrics/cells.csv"):
        c = o.read_csv("weekly/metrics/cells.csv")
        c = c[c["breakdown"] == "overall"]
        for gran, label in (("day", "journalière"), ("hour", "horaire")):
            g = c[c["granularity"] == gran]
            if g.empty:
                continue
            piv = g.pivot_table(index=["approach", "strategy", "method"], columns="horizon_group", values="mae")
            section(f"Maille {label} par tronçon : MAE par groupe d'horizon (cellules communes ; oracle = "
                    "erreur de désagrégation seule ; approche ring = répartition spatiale du niveau du cercle)",
                    markdown_table(piv.reset_index(), max_rows=80))
    if o.exists("weekly/coherence_checks.csv"):
        coh = o.read_csv("weekly/coherence_checks.csv")
        section("Cohérence des niveaux (prévision de référence)", markdown_table(coh, floatfmt="{:.2e}"))
        val = "max_abs_deviation_or_count"
        if val in coh:
            bad = coh[coh[val] > 1e-6]
            section("Problèmes de cohérence détectés (écart > 1e-6)",
                    markdown_table(bad, floatfmt="{:.2e}") if len(bad) else "Aucun.")


def _flatten(d, prefix: str = "") -> dict:
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(_flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def _pdf(ctx: "RunContext") -> None:
    """Rapport PDF principal à la racine du dossier d'exécution (D28, D29).

    Simulation hebdomadaire : analyse scientifique complète (`periph.run_analysis`) ; autres exécutions : rapport
    générique du dossier. matplotlib et reportlab sont facultatifs (le rapport Markdown reste disponible).
    """
    import logging
    log = logging.getLogger(__name__)
    try:
        import matplotlib  # noqa: F401
        import reportlab  # noqa: F401
    except ImportError as exc:
        log.warning("Rapport PDF non produit (installer l'extra « report ») : %s", exc)
        return
    root = ctx.outputs.root
    w = ctx.settings.weekly_forecast
    if w.enabled and (root / "forecasts").is_dir():
        from periph.run_analysis import analyse_run
        try:
            s = analyse_run(root)
            if not s["ok"]:
                log.warning("Rapport PDF : %d omission(s) signalée(s) dans analysis/manifest.json", len(s["problems"]))
            return
        except Exception:      # noqa: BLE001 — l'analyse ne doit pas faire échouer la simulation
            log.exception("Analyse de l'exécution en échec : rapport générique du dossier à la place")
    from periph.pdf_report import build_pdf_report
    build_pdf_report(root, f"Rapport d'exécution {ctx.run_id}", exclude_dirs=("cache",))
