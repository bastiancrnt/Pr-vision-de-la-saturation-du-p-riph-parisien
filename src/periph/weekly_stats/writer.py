"""Sorties d'un bloc (CSV, figures, section du rapport) et assemblage du rapport PDF de la campagne.

Chaque bloc écrit dans son dossier (`01_evolution_structurelle/`, ...) ses CSV détaillés, ses figures, sa section
sérialisée (`section.json`) et ses constats chiffrés (`findings.json`). Un bloc non relancé est relu sur disque :
le PDF est toujours réassemblé à partir des sections disponibles. Le rendu réutilise `periph.report` (document,
PDF, manifeste d'exhaustivité D29) : chaque figure est intégrée ; chaque CSV est soit reproduit (tableau du
rapport), soit déclaré comme synthétisé dans l'index des résultats détaillés du bloc (nombre de lignes et
contenu), conformément à la demande de ne pas reproduire intégralement les tables détaillées.
"""
from __future__ import annotations

import json
import logging
import shutil
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from periph.report.document import Block, Report, Section
from periph.report.style import save as save_fig

log = logging.getLogger("periph.weekly_stats")

FOLDERS = {0: "00_qualite_perimetre", 1: "01_evolution_structurelle", 2: "02_saisonnalite", 3: "03_calendrier",
           4: "04_structure_spatiale", 5: "05_residus_previsibilite", 6: "06_synthese"}
TITLES = {0: "Qualité des données et périmètre", 1: "Évolution structurelle du trafic", 2: "Saisonnalité annuelle",
          3: "Influence du calendrier", 4: "Structure spatiale à la maille hebdomadaire",
          5: "Résidus et prévisibilité des références", 6: "Synthèse scientifique"}


def _jsonable(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if isinstance(v, (pd.Timestamp,)):
        return str(v.date())
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_jsonable(x) for x in v]
    return v


class BlockWriter:
    def __init__(self, out_root: Path, number: int) -> None:
        self.root = out_root
        self.number = number
        self.folder = FOLDERS[number]
        self.dir = out_root / self.folder
        if self.dir.exists():
            shutil.rmtree(self.dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sec = Section(self.folder, TITLES[number])
        self.findings: dict[str, Any] = {}
        self.details: list[dict] = []
        self.errors: list[str] = []

    # ------------------------------------------------------------------ fichiers
    def rel(self, p: Path) -> str:
        return p.relative_to(self.root).as_posix()

    def csv(self, df: pd.DataFrame, name: str, desc: str = "") -> str:
        p = self.dir / f"{name}.csv"
        df.to_csv(p, index=False, encoding="utf-8-sig", float_format="%.6g")
        rel = self.rel(p)
        self.details.append({"fichier": rel, "lignes": len(df), "contenu": desc or name.replace("_", " ")})
        return rel

    def table(self, df: pd.DataFrame, caption: str, name: str | None = None, max_rows: int | None = 40,
              formats: dict | None = None, index_columns: int = 1, desc: str = "") -> None:
        """Tableau du rapport ; `name` : CSV complet enregistré (tableau = copie ou extrait signalé)."""
        if df is None or df.empty:
            self.sec.unavailable(caption, "tableau vide (effectifs insuffisants ou données absentes)")
            return
        src = None
        if name:
            src = self.csv(df, name, desc or caption)
            if max_rows is None or len(df) <= max_rows:
                self.details = [d for d in self.details if d["fichier"] != src]      # reproduit intégralement
        self.sec.table(_round(df), caption, source=src, label=name or "", formats=formats or {},
                       max_rows=max_rows, index_columns=index_columns)

    def fig(self, fig, name: str, caption: str, legend_rows: int = 0) -> None:
        p = save_fig(fig, self.dir / f"{name}.png", legend_rows=legend_rows)
        self.sec.figure(self.rel(p), caption, label=name)

    # ------------------------------------------------------------------ texte
    def heading(self, text: str, level: int = 2) -> None:
        self.sec.heading(text, level)

    def p(self, text: str) -> None:
        self.sec.p(text)

    def bullets(self, items: list[str]) -> None:
        self.sec.bullets(items)

    def note(self, text: str) -> None:
        self.sec.note(text)

    def methods(self, items: list[str]) -> None:
        self.sec.heading("Méthodes de calcul", 3)
        self.sec.bullets(items)

    def warn(self, text: str) -> None:
        self.sec.note("Avertissement méthodologique : " + text)

    def unavailable(self, what: str, reason: str) -> None:
        self.sec.unavailable(what, reason)

    def find(self, key: str, value: Any) -> None:
        self.findings[key] = _jsonable(value)

    def safe(self, label: str, func: Callable, *args, **kw) -> Any:
        """Exécute une analyse ; en cas d'erreur, l'analyse est signalée indisponible et le bloc continue."""
        try:
            return func(*args, **kw)
        except Exception as exc:          # noqa: BLE001
            msg = f"{type(exc).__name__}: {exc}"
            log.error("Bloc %d, %s : %s\n%s", self.number, label, msg, traceback.format_exc())
            self.errors.append(f"{label} : {msg}")
            self.sec.unavailable(label, f"erreur pendant le calcul : {msg}")
            from periph.report.style import plt
            plt().close("all")
            return None

    # ------------------------------------------------------------------ fin
    def finish(self) -> None:
        if self.details:
            self.sec.heading("Index des résultats détaillés du bloc", 3)
            idx = pd.DataFrame(self.details)
            self.sec.table(idx, "Fichiers CSV détaillés du bloc (non reproduits intégralement : contenu et effectif "
                           "de lignes ; résultats exhaustifs dans le dossier du bloc)", index_columns=1,
                           synthesis="index des fichiers détaillés (contenu et nombre de lignes)",
                           sources=[d["fichier"] for d in self.details])
        if self.errors:
            self.sec.status = "error"
            self.sec.message = " | ".join(self.errors)[:500]
        (self.dir / "section.json").write_text(json.dumps(asdict(self.sec), ensure_ascii=False, default=str),
                                               encoding="utf-8")
        (self.dir / "findings.json").write_text(json.dumps(self.findings, ensure_ascii=False, indent=1, default=str),
                                                encoding="utf-8")


def _round(df: pd.DataFrame) -> pd.DataFrame:
    """Arrondi d'affichage (4 chiffres significatifs utiles) : les CSV gardent la précision complète."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].round(4)
    return out


def load_section(root: Path, number: int) -> Section | None:
    p = root / FOLDERS[number] / "section.json"
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return Section(d["key"], d["title"], [Block(**b) for b in d["blocks"]], d.get("status", "generated"),
                   d.get("message", ""))


def load_findings(root: Path, number: int) -> dict:
    p = root / FOLDERS[number] / "findings.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def render(report: Report, root: Path, pdf_name: str, expected: list[tuple[str, str]]) -> dict:
    """PDF + manifeste d'exhaustivité (réutilise periph.report)."""
    from periph.report.manifest import build_manifest, manifest_annex, write_manifest
    from periph.report.pdf import render_pdf
    dirs = [f for f in FOLDERS.values() if (root / f).is_dir()]
    kw = dict(figure_dirs=dirs, table_dirs=dirs, expected_sections=expected, exclude=("cache",))
    report.annexes = [a for a in report.annexes if a.key != "manifeste"]
    pre = build_manifest(report, root, **kw)
    manifest_annex(report, pre)
    stats = render_pdf(report, root, root / pdf_name)
    manifest = build_manifest(report, root, rendered=stats, **kw)
    write_manifest(manifest, root / "manifest.json")
    return {"pdf": str(root / pdf_name), "pages": stats["pages"], "figures": len(stats["figures"]),
            "tables": len(stats["tables"]), "ok": manifest["ok"], "problems": manifest["problems"]}
