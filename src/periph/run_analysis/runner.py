"""Analyse complète d'un dossier d'exécution et rapport PDF principal (D29).

`analyse_run` lit les artefacts d'une exécution (prévisions, diagnostics, configuration figée, artefacts partagés),
calcule les analyses par famille (une section par module, sorties dans `analysis/<NN_famille>/`), assemble le
document, écrit `rapport.pdf` à la racine du dossier et le manifeste d'exhaustivité. Aucun modèle n'est réentraîné
et aucune prévision n'est recalculée ; les tables intermédiaires coûteuses sont mises en cache
(`analysis/cache/`). `report_only=True` régénère seulement le PDF à partir de `analysis/document.json`.
"""
from __future__ import annotations

import logging
import shutil
import time
import traceback
from pathlib import Path

from periph.report.document import Report, Section
from periph.run_analysis.context import ANALYSIS_DIR, Analysis, RunArtifacts, SectionWriter, provenance_table
from periph.run_analysis.sections import REGISTRY, module

log = logging.getLogger(__name__)
PDF_NAME = "rapport.pdf"
DOCUMENT = "document.json"
MANIFEST = "manifest.json"
# Ordre de calcul : sections hebdomadaires, puis mailles fines (après désignation des prévisions illustrées),
# contrôles, paramètres, et enfin conclusions et synthèse.
WEEKLY_KEYS = ["01", "02", "03", "04", "05", "06", "07", "08", "09"]
FINE_KEYS = ["10", "11", "12", "13", "14", "15", "16"]
LAST_KEYS = ["17", "00"]


class AnalysisError(RuntimeError):
    pass


def analyse_run(run_dir: Path | str, *, report_only: bool = False, shapes: bool = True, force: bool = False,
                output: str = PDF_NAME) -> dict:
    """Analyse un dossier d'exécution de prévision hebdomadaire et écrit le rapport PDF ; renvoie un résumé."""
    run_dir = Path(run_dir).resolve()
    out = run_dir / ANALYSIS_DIR
    if report_only:
        if not (out / DOCUMENT).is_file():
            raise AnalysisError(f"{out / DOCUMENT} absent : lancer d'abord l'analyse complète (sans --report-only)")
        report = Report.load(out / DOCUMENT)
        return _render(report, run_dir, output, time.time())
    t0 = time.time()
    art = RunArtifacts.open(run_dir)
    if art.settings is None:
        raise AnalysisError(f"configuration de l'exécution illisible : {art.config_error}")
    if not art.weekly or not art.weekly.enabled or not (run_dir / "forecasts").is_dir():
        raise AnalysisError("ce dossier ne contient pas de simulation de prévision hebdomadaire (forecasts/ absent)")
    if art.processed is None:
        raise AnalysisError(f"dossier des artefacts partagés introuvable : {art.settings.paths.processed_dir}")
    _clean(out)
    report = Report(f"Analyse de l'exécution {art.run_id}",
                    "Prévision hebdomadaire du taux d'occupation du boulevard périphérique — rapport d'analyse",
                    cover=_cover(art))
    an = Analysis(art, out, report)
    sections = {key: report.section(key, title) for key, title, _ in REGISTRY}
    modules = {key[:2]: (key, mod) for key, _, mod in REGISTRY}

    def run(prefix: str) -> None:
        key, mod = modules[prefix]
        sec = sections[key]
        t = time.time()
        try:
            module(mod).build(SectionWriter(an, sec, key))
        except Exception as exc:          # noqa: BLE001 — une famille en échec n'empêche pas le rapport
            log.error("Section %s en échec : %s\n%s", key, exc, traceback.format_exc())
            sec.status, sec.message = "error", f"{type(exc).__name__}: {exc}"
            sec.unavailable(f"suite de la section « {sec.title} »", f"erreur pendant le calcul : {sec.message}")
            an.unavailable.append((sec.title, "section incomplète", sec.message))
            an.anomaly("Analyse", f"section {key} interrompue par une erreur : {sec.message}", "à corriger")
        finally:
            from periph.report.style import plt
            plt().close("all")
        log.info("Section %s : %.1f s", key, time.time() - t)

    an.findings["provenance"] = provenance_table(art)
    if shapes:
        try:
            from periph.run_analysis.shapes import ShapeStore
            an.shapes = ShapeStore(art)
        except Exception as exc:          # noqa: BLE001 — analyses fines signalées indisponibles
            log.error("Facteurs de forme non reconstruits : %s", exc)
            an.anomaly("Analyse", f"facteurs de forme non reconstruits ({exc}) : analyses journalières et horaires "
                       "indisponibles", "à examiner")
    from periph.run_analysis.evaluation import WeeklyEval
    an.ev = WeeklyEval(an)
    an.ev.build(force=force)
    for k in WEEKLY_KEYS[:-1]:            # 01 à 08
        run(k)
    if an.shapes is not None:
        try:
            from periph.run_analysis.cells import CellMetrics
            from periph.run_analysis.sections._common import display
            an.cells = CellMetrics(an, an.ev, display(an))
            an.cells.build(force=force)
        except Exception as exc:          # noqa: BLE001
            log.error("Mailles fines non calculées : %s\n%s", exc, traceback.format_exc())
            an.cells = None
            an.anomaly("Analyse", f"métriques des mailles fines non calculées ({exc})", "à examiner")
    for k in ["09"] + FINE_KEYS:
        run(k)
    from periph.run_analysis.sections.s15_coherence import anomalies_block
    for k in LAST_KEYS:
        run(k)
    anomalies_block(sections["15_coherence_validation"], an)
    _annexes(an)
    report.save(out / DOCUMENT)
    return _render(report, run_dir, output, t0)


def _clean(out: Path) -> None:
    """Supprime les sorties d'une analyse précédente (sauf le cache)."""
    if not out.is_dir():
        return
    for p in out.iterdir():
        if p.name == "cache":
            continue
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()


def _cover(art: RunArtifacts) -> list[tuple[str, str]]:
    exp, meta = art.experiment, art.meta
    w = art.weekly
    return [("Exécution", art.run_id), ("Configuration", str(meta.get("config_file", ""))),
            ("Années de validation", ", ".join(map(str, w.validation_years))),
            ("Politique de couverture", str(exp.get("coverage_policy", w.coverage_policy))),
            ("Commit", str(meta.get("git", {}).get("commit", ""))[:12]
             + (" (arbre modifié)" if meta.get("git", {}).get("dirty") else "")),
            ("Fin de la simulation", str(exp.get("finished_at", ""))),
            ("Rapport généré le", time.strftime("%Y-%m-%d %H:%M"))]


def _annexes(an: Analysis) -> None:
    from periph.report.folder import add_csv, add_markdown, humanize, natural_key
    art, report = an.art, an.report
    root = art.run_dir
    # A. Artefacts CSV de la simulation non encore repris dans le corps du rapport.
    used = set()
    for _, b in report.blocks():
        if b.kind == "table" and b.path:
            used.add(b.path)
        used |= set(b.meta.get("sources", []))
    rest = sorted((p for p in (root / "weekly").rglob("*.csv") if p.relative_to(root).as_posix() not in used),
                  key=lambda p: natural_key(p.relative_to(root).as_posix()))
    if rest:
        sec = report.section("annexe_artefacts", "Artefacts de la simulation (tableaux complémentaires)", annex=True)
        sec.p("Fichiers CSV enregistrés par la simulation qui ne sont pas déjà reproduits ou synthétisés dans le corps "
              "du rapport : reproduits intégralement lorsqu'ils sont de taille raisonnable, sinon synthétisés.")
        current = None
        for p in rest:
            rel = p.relative_to(root)
            folder = rel.parent.as_posix()
            if folder != current:
                sec.heading(folder)
                current = folder
            add_csv(sec, p, root, humanize(p.stem))
    # B. Ancienne reconstruction horaire D12 (hors politique adaptative).
    sec = report.section("annexe_d12", "Ancienne reconstruction horaire D12 (hors politique adaptative)", annex=True)
    sec.p("La reconstruction horaire D12 (k_offline / k_causal) appartient à la chaîne horaire antérieure. Elle n'est "
          "pas utilisée par la politique adaptative analysée dans ce rapport ; ses résultats sont présentés à part et "
          "ne doivent pas être mélangés avec la reconstruction adaptative (section 3).")
    prov = an.findings.get("provenance")
    if prov is not None and len(prov):
        sec.table(prov[prov["step"].isin(["reconstruction", "reconstruction_evaluation"])],
                  "Provenance des artefacts de la reconstruction D12", index_columns=1)
    ev = art.p_csv("reconstruction/evaluation.csv")
    if ev is not None:
        sec.table(ev, "Évaluation par masquage de la reconstruction D12 (artefact partagé "
                  "processed/reconstruction/evaluation.csv)", max_rows=60)
    else:
        sec.unavailable("évaluation D12", "processed/reconstruction/evaluation.csv absent")
    # C. Figures de la simulation (dossier figures/ produit par l'étape report).
    figs = sorted((root / "figures").rglob("*.png"), key=lambda p: natural_key(p.relative_to(root).as_posix())) \
        if (root / "figures").is_dir() else []
    if figs:
        sec = report.section("annexe_figures", "Figures produites par l'étape de rapport de la simulation", annex=True)
        sec.p("Figures générées automatiquement par la simulation (versions antérieures à cette analyse). Elles sont "
              "reprises ici par exhaustivité ; les analyses du corps du rapport les remplacent et les complètent.")
        current = None
        for p in figs:
            rel = p.relative_to(root)
            if rel.parent.as_posix() != current:
                current = rel.parent.as_posix()
                sec.heading(" / ".join(humanize(x) for x in rel.parent.parts[1:]) or "Figures")
            sec.figure(rel, humanize(p.stem))
    # D. Rapport texte de la simulation.
    if (root / "report.md").is_file():
        sec = report.section("annexe_report_md", "Rapport texte de la simulation (report.md)", annex=True)
        sec.p("Contenu intégral du rapport Markdown écrit par l'étape `report` de la simulation.")
        add_markdown(sec, root / "report.md", root)


def _render(report: Report, run_dir: Path, output: str, t0: float) -> dict:
    from periph.report.manifest import build_manifest, manifest_annex, write_manifest
    from periph.report.pdf import render_pdf
    expected = [(k, t) for k, t, _ in REGISTRY]
    kw = dict(figure_dirs=[ANALYSIS_DIR, "figures"], table_dirs=[ANALYSIS_DIR, "weekly"],
              expected_sections=expected,
              exclude=(f"{ANALYSIS_DIR}/cache", f"{ANALYSIS_DIR}/{MANIFEST.rsplit('.', 1)[0]}"))
    report.annexes = [a for a in report.annexes if a.key != "manifeste"]
    pre = build_manifest(report, run_dir, **kw)
    manifest_annex(report, pre)
    stats = render_pdf(report, run_dir, run_dir / output)
    manifest = build_manifest(report, run_dir, rendered=stats, **kw)
    write_manifest(manifest, run_dir / ANALYSIS_DIR / MANIFEST)
    summary = {"pdf": str(run_dir / output), "pages": stats["pages"], "figures": len(stats["figures"]),
               "tables": len(stats["tables"]), "sections": len(report.sections), "annexes": len(report.annexes),
               "ok": manifest["ok"], "problems": manifest["problems"],
               "unavailable": len(manifest["unavailable_analyses"]), "seconds": round(time.time() - t0, 1)}
    log.info("Rapport : %s (%d pages, %d figures, %d tableaux) ; exhaustivité %s", summary["pdf"], summary["pages"],
             summary["figures"], summary["tables"], "conforme" if summary["ok"] else "OMISSIONS")
    return summary
