"""Point d'entrée en ligne de commande.

Exemples :
    python -m periph steps                                  # liste des étapes et groupes
    python -m periph run                                    # pipeline complet (étapes à jour sautées)
    python -m periph run --steps prepare                    # préparation des données
    python -m periph run --steps datasets --with-deps       # une étape et ses dépendances
    python -m periph run --steps train_evaluate report      # entraînement / évaluation
    python -m periph run --set selection.min_valid_coverage=0.7 --force
    python -m periph run --steps final_backtest --confirm-final-backtest   # sur décision explicite
    python -m periph analyse artifacts/runs/<run_id>        # analyse complète d'une exécution + rapport.pdf (D29)
    python -m periph rapport artifacts/runs/<run_id>        # régénère seulement le PDF (aucun calcul)
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from periph.config import DEFAULT_CONFIG_PATH, ConfigError, load_settings
from periph.pipeline.runner import PipelineError, run_pipeline
from periph.pipeline.steps import GROUPS, STEPS
from periph.run_context import setup_logging, start_run


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="periph", description="Pipeline de prévision du trafic du périphérique",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("steps", help="Lister les étapes et groupes")
    chk = sub.add_parser("check-config", help="Valider la configuration sans rien exécuter")
    run = sub.add_parser("run", help="Exécuter des étapes")
    for p in (chk, run):
        p.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
        p.add_argument("--set", dest="overrides", action="append", default=[], metavar="SECTION.CLE=VALEUR")
    run.add_argument("--steps", nargs="+", default=["all"])
    run.add_argument("--with-deps", action="store_true", help="Ajouter les étapes amont (sautées si à jour)")
    run.add_argument("--force", action="store_true", help="Rejouer même les étapes à jour")
    run.add_argument("--confirm-final-backtest", action="store_true",
                     help="Autoriser le backtest final (exige aussi periods.backtest_enabled: true)")
    ana = sub.add_parser("analyse", help="Analyser un dossier d'exécution et produire rapport.pdf (D29)")
    ana.add_argument("run_dir", type=Path)
    ana.add_argument("--no-shapes", action="store_true", help="Sans reconstruction des facteurs de forme")
    ana.add_argument("--force", action="store_true", help="Ignorer le cache de l'analyse")
    rap = sub.add_parser("rapport", help="Régénérer seulement le PDF d'une analyse existante (D29)")
    rap.add_argument("run_dir", type=Path)
    return ap


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # accents lisibles dans PowerShell, y compris sortie redirigée
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    if args.command == "steps":
        for name, st in STEPS.items():
            deps = ", ".join(st.depends_on) or "-"
            print(f"{name:<27} {st.description}  [dépend de : {deps}]")
        print("\nGroupes :")
        for g, names in GROUPS.items():
            print(f"  {g:<10} {' '.join(names)}")
        return 0
    if args.command in ("analyse", "rapport"):
        from periph.run_analysis.__main__ import main as analysis_main
        argv2 = [str(args.run_dir)]
        if args.command == "rapport":
            argv2.append("--report-only")
        else:
            argv2 += (["--no-shapes"] if args.no_shapes else []) + (["--force"] if args.force else [])
        return analysis_main(argv2)
    try:
        settings = load_settings(args.config, args.overrides)
    except ConfigError as e:
        print(f"Configuration invalide : {e}", file=sys.stderr)
        return 2
    if args.command == "check-config":
        print("Configuration valide.")
        return 0
    ctx = start_run(settings, args.config, args.overrides, force=args.force)
    try:
        journal = run_pipeline(ctx, args.steps, args.with_deps, args.confirm_final_backtest)
    except PipelineError as e:
        logging.getLogger("periph").error("%s", e)
        return 2
    for entry in journal:
        print(f"{entry['step']:<27} {entry['status']}")
    print(f"Sorties de l'exécution : {ctx.run_dir}")
    return 0


if __name__ == "__main__":
    setup_logging(None)
    sys.exit(main())
