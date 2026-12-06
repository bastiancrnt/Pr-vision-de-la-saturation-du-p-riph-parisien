#!/usr/bin/env python
"""Campagne d'analyse statistique approfondie de la maille hebdomadaire (prévision initiale annuelle, cible k).

Lit les artefacts d'une exécution existante (par défaut artifacts/runs/20261206_150553_ab6a699b) sans les modifier
ni relancer de simulation ; n'utilise aucune donnée de 2026. Blocs :
  0 qualité et périmètre, 1 évolution structurelle, 2 saisonnalité, 3 calendrier, 4 structure spatiale,
  5 résidus et prévisibilité, 6 synthèse.
Résultats : reports/analyse_statistique_hebdomadaire/<bloc>/ (CSV, figures) et rapport.pdf à la racine.

Usage :
    python analyse_statistique_hebdomadaire.py                         # tous les blocs + rapport
    python analyse_statistique_hebdomadaire.py --blocks 2 3            # blocs 2 et 3, rapport réassemblé
    python analyse_statistique_hebdomadaire.py --report-only           # PDF seul à partir des sections enregistrées
    python analyse_statistique_hebdomadaire.py --set uncertainty.n_boot=1000 --set period.comparison_years=[2022,2023,2024,2025]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from periph.weekly_stats.config import BLOCK_NAMES, CampaignConfigError, load_config  # noqa: E402
from periph.weekly_stats.runner import run_campaign  # noqa: E402


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="fichier YAML (défaut : configs/analyse_statistique_hebdomadaire.yaml)")
    ap.add_argument("--blocks", nargs="+", type=int, default=None,
                    help="blocs à exécuter : " + ", ".join(f"{k} {v}" for k, v in BLOCK_NAMES.items()))
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="CLE=VALEUR",
                    help="surcharge d'un paramètre (clé pointée, valeur YAML/JSON) ; répétable")
    ap.add_argument("--no-cache", action="store_true", help="relit les artefacts sans le cache du panel")
    ap.add_argument("--report-only", action="store_true", help="réassemble le PDF sans recalculer de bloc")
    args = ap.parse_args()
    try:
        cfg = load_config(args.config, args.overrides, args.blocks)
    except CampaignConfigError as exc:
        print(f"Configuration invalide : {exc}", file=sys.stderr)
        return 2
    out = run_campaign(cfg, use_cache=not args.no_cache, report_only=args.report_only)
    print(f"Rapport : {out['pdf']} ({out['pages']} pages, {out['figures']} figures, {out['tables']} tableaux) ; "
          f"manifeste {'conforme' if out['ok'] else 'NON conforme : ' + str(len(out['problems'])) + ' problème(s)'}")
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
