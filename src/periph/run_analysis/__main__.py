"""`python -m periph.run_analysis <dossier d'exécution> [--report-only] [--no-shapes] [--force]`."""
from __future__ import annotations

import argparse
import logging
import sys

from periph.run_analysis.runner import AnalysisError, analyse_run


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m periph.run_analysis",
                                description="Analyse complète d'un dossier d'exécution et rapport PDF principal.")
    p.add_argument("run_dir", help="dossier d'exécution (artifacts/runs/<run_id>)")
    p.add_argument("--report-only", action="store_true",
                   help="régénère seulement le PDF à partir de analysis/document.json (aucun calcul)")
    p.add_argument("--no-shapes", action="store_true",
                   help="ne reconstruit pas les facteurs de forme (sections journalière et horaire indisponibles)")
    p.add_argument("--force", action="store_true", help="ignore le cache analysis/cache/")
    p.add_argument("--output", default="rapport.pdf", help="nom du PDF à la racine du dossier (défaut : rapport.pdf)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")
    try:
        s = analyse_run(a.run_dir, report_only=a.report_only, shapes=not a.no_shapes, force=a.force, output=a.output)
    except (AnalysisError, FileNotFoundError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 2
    print(f"PDF : {s['pdf']}")
    print(f"Pages : {s['pages']} ; figures : {s['figures']} ; tableaux : {s['tables']} ; sections : {s['sections']} ; "
          f"annexes : {s['annexes']} ; analyses indisponibles : {s['unavailable']} ; durée : {s['seconds']} s")
    if s["ok"]:
        print("Contrôle d'exhaustivité : conforme (aucune omission)")
    else:
        print(f"Contrôle d'exhaustivité : {len(s['problems'])} omission(s)")
        for x in s["problems"]:
            print(f"  - {x}")
    return 0 if s["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
