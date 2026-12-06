"""Orchestration de la campagne : configuration, panel, blocs demandés, assemblage du rapport PDF.

Un bloc non demandé n'est pas recalculé : sa section enregistrée (`section.json`) est relue si elle existe, sinon
il apparaît comme « non exécuté » dans le rapport. Le PDF est toujours reconstruit à partir des sections présentes.
Aucune simulation n'est relancée ; aucune donnée de 2026 n'est lue (garde-fou au chargement du panel).
"""
from __future__ import annotations

import datetime as dt
import importlib
import json
import logging
import time
from pathlib import Path

import pandas as pd
import yaml

from periph.report.document import Report, Section
from periph.weekly_stats.config import BLOCK_NAMES, CampaignConfig
from periph.weekly_stats.writer import FOLDERS, TITLES, BlockWriter, load_section, render

log = logging.getLogger("periph.weekly_stats")

MODULES = {0: "b0_quality", 1: "b1_structure", 2: "b2_seasonality", 3: "b3_calendar", 4: "b4_spatial",
           5: "b5_residuals", 6: "b6_synthesis"}


def run_block(n: int, cfg: CampaignConfig, panel) -> dict:
    mod = importlib.import_module(f"periph.weekly_stats.{MODULES[n]}")
    w = BlockWriter(cfg.output_dir, n)
    t0 = time.perf_counter()
    log.info("Bloc %d (%s) : début", n, BLOCK_NAMES[n])
    w.safe(f"bloc {n}", mod.build, w, panel)
    w.finish()
    dur = time.perf_counter() - t0
    log.info("Bloc %d : terminé en %.0f s (%d constats, %d erreurs)", n, dur, len(w.findings), len(w.errors))
    return {"bloc": n, "durée_s": round(dur, 1), "constats": len(w.findings), "erreurs": len(w.errors)}


def _intro(report: Report, cfg: CampaignConfig, panel, executed: list[dict]) -> None:
    s = report.section("introduction", "Objet, périmètre et méthode générale")
    s.p("Campagne exploratoire de la variabilité hebdomadaire du taux d'occupation k du boulevard périphérique, au "
        "service de la prévision initiale annuelle (stratégie A). Deux approches : globale (cercles intérieur PI et "
        "extérieur PE) et locale (tronçons sélectionnés). Aucun modèle n'est modifié ni choisi ; aucune simulation "
        "n'est relancée ; aucune donnée de 2026 n'est utilisée (garde-fou au chargement, D11).")
    s.bullets([
        f"Période principale : {min(cfg.years)}-{max(cfg.years)} ; sous-période comparative : "
        f"{min(cfg.comparison_years)}-{max(cfg.comparison_years)} ; années candidates atypiques : "
        f"{', '.join(map(str, cfg.period.atypical_candidate_years))}.",
        f"Série principale : {cfg.data.main_series} (niveau hebdomadaire de la politique d'apprentissage de "
        "l'exécution : semaines observées et reconstruites retenues) ; variantes de sensibilité : "
        f"{', '.join(cfg.data.sensitivity_series)}.",
        "Semaines ISO tronquées aux bords de la période : " + ("exclues." if cfg.period.exclude_boundary_weeks
                                                                else "conservées et signalées."),
        "Valeurs manquantes jamais remplacées par 0 ; jointures par identifiant de tronçon (iu_ac) uniquement ; "
        "état de trafic jamais utilisé.",
        f"Incertitude : bootstrap en blocs de {cfg.uncertainty.block_weeks} semaines ({cfg.uncertainty.n_boot} "
        f"tirages, IC {cfg.uncertainty.ci_level:.0%}) ; comparaisons multiples : Benjamini-Hochberg "
        f"(seuil {cfg.stats.fdr_alpha}).",
        "Les meilleures variantes sont désignées a posteriori ; les comparaisons portent sur des populations "
        "identiques ; les commentaires décrivent les résultats calculés sans causalité affirmée."])
    if executed:
        s.table(pd.DataFrame(executed), "Blocs exécutés lors de cette génération", index_columns=1)
    if panel is not None:
        s.table(pd.DataFrame([{"artefact": k, "source": v} for k, v in panel.sources.items()
                              if not isinstance(v, list)]),
                "Artefacts de l'exécution de référence réutilisés", index_columns=1)


def build_report(cfg: CampaignConfig, panel, executed: list[dict]) -> dict:
    title = cfg.report.title
    report = Report(title, f"Exécution de référence {cfg.run_dir.name} — {min(cfg.years)}-{max(cfg.years)}",
                    cover=[("Exécution de référence", cfg.run_dir.name),
                           ("Période", f"{min(cfg.years)}-{max(cfg.years)} (comparaison "
                                       f"{min(cfg.comparison_years)}-{max(cfg.comparison_years)})"),
                           ("Cible", "taux d'occupation k, maille semaine ISO"),
                           ("Configuration", cfg.path.name),
                           ("Généré le", dt.datetime.now().strftime("%Y-%m-%d %H:%M"))])
    _intro(report, cfg, panel, executed)
    expected = [("introduction", "Objet, périmètre et méthode générale")]
    for n in sorted(FOLDERS):
        sec = load_section(cfg.output_dir, n)
        if sec is None:
            sec = Section(FOLDERS[n], TITLES[n], status="unavailable", message="bloc non exécuté")
            sec.unavailable(TITLES[n], "bloc non exécuté : lancer la campagne avec --blocks " + str(n))
        report.sections.append(sec)
        expected.append((FOLDERS[n], TITLES[n]))
    ann = report.section("parametres", "Paramètres de la campagne", annex=True)
    ann.p(f"Fichier de configuration : {cfg.path} ; valeurs effectives (surcharges comprises) :")
    ann.bullets([ln for ln in yaml.safe_dump(cfg.to_dict(), allow_unicode=True, sort_keys=False).splitlines()
                 if ln.strip()][:400])
    return render(report, cfg.output_dir, cfg.report.pdf_name, expected)


def run_campaign(cfg: CampaignConfig, use_cache: bool = True, report_only: bool = False) -> dict:
    from periph.run_context import setup_logging
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(cfg.output_dir / "execution.log")
    (cfg.output_dir / "configuration_effective.json").write_text(
        json.dumps(cfg.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("Campagne : exécution %s, sortie %s, blocs %s", cfg.run_dir, cfg.output_dir,
             "aucun (rapport seul)" if report_only else cfg.blocks)
    panel = None
    executed: list[dict] = []
    blocks = [] if report_only else sorted(int(b) for b in cfg.blocks)
    if any(b != 6 for b in blocks):
        from periph.weekly_stats.data import load_panel
        panel = load_panel(cfg, use_cache=use_cache)
        log.info("Panel : %d unités-semaines, %d semaines calendaires", len(panel.frame), len(panel.weeks))
    for n in blocks:
        executed.append(run_block(n, cfg, panel))
    out = build_report(cfg, panel, executed)
    log.info("Rapport : %s (%s pages, %s figures, manifeste %s)", out["pdf"], out["pages"], out["figures"],
             "conforme" if out["ok"] else "NON conforme")
    for p in out["problems"]:
        log.warning("Manifeste : %s", p)
    return out
