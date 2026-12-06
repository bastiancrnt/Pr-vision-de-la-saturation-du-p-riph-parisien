"""Rapport PDF générique d'un dossier de résultats (D28, étendu par D29).

Le PDF est le document principal de consultation : il intègre toutes les figures PNG, les tables CSV (intégrales
ou synthétisées), les notes Markdown et les petits JSON du dossier, avec page de garde, table des matières
paginée, sections numérotées et contrôle d'exhaustivité (`rapport_manifeste.json`). Implémentation :
`periph.report.folder` ; ce module conserve l'interface historique.

Pour un dossier d'exécution de la simulation hebdomadaire, l'analyse scientifique complète est produite par
`python -m periph.run_analysis <dossier>`.

Usage : `python -m periph.pdf_report <dossier> [--title "..."] [--output rapport.pdf]`.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from periph.report.folder import ROOT_SECTION, build_folder_pdf, humanize, natural_key

DEFAULT_NAME = "rapport.pdf"
__all__ = ["DEFAULT_NAME", "ROOT_SECTION", "Figure", "build_pdf_report", "discover", "humanize", "natural_key"]


@dataclass(frozen=True)
class Figure:
    path: Path
    section: str          # chemin relatif du dossier (clé de tri)
    title: str


def discover(root: Path, exclude_dirs: tuple[str, ...] = ()) -> list[Figure]:
    """PNG du dossier, triés par section puis par nom (ordre naturel)."""
    figs = []
    for p in root.rglob("*.png"):
        rel = p.relative_to(root)
        if any(part in exclude_dirs or part.startswith(".") for part in rel.parts[:-1]):
            continue
        rel_dir = rel.parent.as_posix()
        figs.append(Figure(p, "" if rel_dir == "." else rel_dir, humanize(p.stem)))
    return sorted(figs, key=lambda f: (f.section != "", natural_key(f.section), natural_key(f.path.name)))


def build_pdf_report(root: Path | str, title: str | None = None, output: str = DEFAULT_NAME,
                     exclude_dirs: tuple[str, ...] = ()) -> dict:
    """Construit `<root>/<output>` (contenu scientifique complet du dossier) ; renvoie ses métadonnées."""
    return build_folder_pdf(root, title, output, exclude_dirs)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Rapport PDF complet d'un dossier de résultats.")
    ap.add_argument("root", type=Path)
    ap.add_argument("--title", default=None)
    ap.add_argument("--output", default=DEFAULT_NAME)
    a = ap.parse_args(argv)
    meta = build_pdf_report(a.root, a.title, a.output)
    print(f"{meta['path']} : {meta['n_figures']} figures, {meta['n_sections']} sections, {meta['n_pages']} pages")
    for p in meta["problems"]:
        print(f"OMISSION : {p}")


if __name__ == "__main__":
    main()
