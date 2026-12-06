"""Rapport PDF générique d'un dossier de résultats quelconque (analyses exploratoires, études, campagnes).

Tout le contenu scientifique du dossier est intégré : figures PNG, tables CSV (intégrales si raisonnables,
sinon synthèse statistique explicite), notes Markdown (titres, paragraphes, tableaux) et petits JSON.
Une section par sous-dossier de premier niveau (ordre naturel des noms : `2_a` avant `10_b`), le contenu de la
racine en premier ; un sous-dossier plus profond devient une sous-section. Le manifeste d'exhaustivité est
écrit à côté du PDF. Aucun fichier source n'est modifié.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from periph.report.document import Report, Section
from periph.report.manifest import build_manifest, manifest_annex, write_manifest

ROOT_SECTION = "Vue d'ensemble"
MANIFEST = "rapport_manifeste.json"
MAX_FULL_ROWS = 80
MAX_FULL_COLS = 14
SKIP_SUFFIXES = (".tmp",)


def natural_key(text: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def humanize(name: str) -> str:
    """`03_comparaison_methodes` -> `Comparaison methodes`."""
    s = re.sub(r"^\d+[_\-. ]*", "", name).replace("_", " ").replace("-", " ").strip() or name
    return s[:1].upper() + s[1:]


def add_csv(sec: Section, path: Path, root: Path, caption: str) -> None:
    """Tableau CSV : intégral s'il est raisonnable, sinon synthèse (effectifs, statistiques, premières lignes)."""
    rel = path.relative_to(root).as_posix()
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except Exception as exc:    # noqa: BLE001 - fichier illisible : signalé
        sec.unavailable(f"tableau {rel}", f"lecture impossible ({exc})")
        return
    if len(df) <= MAX_FULL_ROWS and df.shape[1] <= MAX_FULL_COLS:
        sec.table(df, caption, source=rel)
        return
    num = df.select_dtypes("number")
    if not num.empty:
        desc = num.describe(percentiles=[0.1, 0.5, 0.9]).T.reset_index().rename(columns={"index": "colonne"})
        sec.table(desc, f"{caption} — statistiques descriptives des colonnes numériques", sources=[rel],
                  synthesis=f"{len(df)} lignes × {df.shape[1]} colonnes : statistiques par colonne numérique")
    cat = [c for c in df.columns if c not in num.columns]
    if cat:
        card = pd.DataFrame({"colonne": cat, "modalités": [df[c].nunique() for c in cat],
                             "plus fréquente": [str(df[c].mode().iloc[0]) if df[c].notna().any() else "" for c in cat]})
        sec.table(card, f"{caption} — colonnes qualitatives", sources=[rel],
                  synthesis="nombre de modalités et modalité la plus fréquente par colonne")
    sec.table(df.iloc[:20, :MAX_FULL_COLS], f"{caption} — premières lignes", source=rel,
              synthesis=f"20 premières lignes et {min(df.shape[1], MAX_FULL_COLS)} premières colonnes sur "
                        f"{len(df)} × {df.shape[1]}")


def add_markdown(sec: Section, path: Path, root: Path) -> None:
    """Notes Markdown : titres -> sous-sections, tableaux -> tableaux, texte -> paragraphes."""
    lines = path.read_text(encoding="utf-8").splitlines()
    buf: list[str] = []
    table: list[str] = []

    def flush_text():
        if buf:
            sec.p(" ".join(x.strip() for x in buf))
            buf.clear()

    def flush_table():
        if len(table) >= 2:
            rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in table]
            rows = [r for r in rows if not all(set(c) <= {"-", ":", " "} for c in r)]   # ligne de séparation
            if rows:
                n = len(rows[0])
                body = [r + [""] * (n - len(r)) for r in rows[1:]]
                sec.table(pd.DataFrame([x[:n] for x in body], columns=rows[0]),
                          f"Tableau de la note {path.name}", sources=[path.relative_to(root).as_posix()])
        table.clear()

    for line in lines:
        if line.lstrip().startswith("|"):
            flush_text()
            table.append(line)
            continue
        flush_table()
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush_text()
            sec.heading(m.group(2).strip(), 2 if len(m.group(1)) <= 2 else 3)
        elif line.strip().startswith(("- ", "* ")):
            flush_text()
            sec.bullets([line.strip()[2:]])
        elif not line.strip():
            flush_text()
        else:
            buf.append(line)
    flush_text()
    flush_table()


def add_json(sec: Section, path: Path, root: Path) -> None:
    rel = path.relative_to(root).as_posix()
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:    # noqa: BLE001
        sec.unavailable(f"fichier {rel}", f"lecture impossible ({exc})")
        return
    flat = pd.json_normalize(obj, sep=".") if isinstance(obj, dict) else pd.DataFrame(obj)
    if isinstance(obj, dict):
        items = {k: v for k, v in flat.iloc[0].items()}
        sec.kv(items, f"Contenu de {path.name}", source=None, label="")
        sec.blocks[-1].meta["sources"] = [rel]
    else:
        sec.table(flat.head(MAX_FULL_ROWS), f"Contenu de {path.name}", sources=[rel])


def folder_report(root: Path | str, title: str | None = None, exclude_dirs: tuple[str, ...] = ()) -> Report:
    root = Path(root)
    report = Report(title or root.name, f"Dossier de résultats : {root.name}")
    dirs = sorted({p.parent for p in root.rglob("*") if p.is_file()},
                  key=lambda d: (d != root, natural_key(d.relative_to(root).as_posix())))
    current: dict[str, Section] = {}
    for d in dirs:
        rel = d.relative_to(root)
        if any(part in exclude_dirs or part.startswith((".", "__")) for part in rel.parts):
            continue
        top = rel.parts[0] if rel.parts else ""
        if top not in current:
            current[top] = report.section(top or "racine", humanize(top) if top else ROOT_SECTION)
        sec = current[top]
        if len(rel.parts) > 1:
            sec.heading(" / ".join(humanize(p) for p in rel.parts[1:]))
        files = sorted((p for p in d.iterdir() if p.is_file() and not p.name.endswith(SKIP_SUFFIXES)),
                       key=lambda p: natural_key(p.name))
        for f in files:
            if f.name.startswith(Path(MANIFEST).stem) or f.suffix.lower() == ".pdf":
                continue
            if f.suffix.lower() == ".md":
                add_markdown(sec, f, root)
        for f in files:
            if f.name.startswith(Path(MANIFEST).stem):
                continue
            if f.suffix.lower() == ".csv":
                add_csv(sec, f, root, humanize(f.stem))
            elif f.suffix.lower() == ".json" and f.stat().st_size < 20000:
                add_json(sec, f, root)
            elif f.suffix.lower() == ".png":
                sec.figure(f.relative_to(root), humanize(f.stem))
    return report


def build_folder_pdf(root: Path | str, title: str | None = None, output: str = "rapport.pdf",
                     exclude_dirs: tuple[str, ...] = ()) -> dict:
    """Construit `<root>/<output>` et le manifeste d'exhaustivité ; renvoie les métadonnées du rapport."""
    from periph.report.pdf import render_pdf
    root = Path(root)
    report = folder_report(root, title, exclude_dirs)
    keep = [d.name for d in root.iterdir() if d.is_dir() and d.name not in exclude_dirs] + ["."]
    scan_dirs = [k for k in keep if k != "."]
    root_files = [p.name for p in root.iterdir() if p.is_file()]
    expected = [(s.key, s.title) for _, s in report.all_sections()]
    pre = build_manifest(report, root, figure_dirs=scan_dirs + [f for f in root_files if f.endswith(".png")],
                         table_dirs=scan_dirs + [f for f in root_files if f.endswith(".csv")],
                         expected_sections=expected, exclude=tuple(f"{e}/" for e in exclude_dirs))
    if report.sections:
        manifest_annex(report, pre)
    stats = render_pdf(report, root, root / output)
    manifest = build_manifest(report, root, figure_dirs=scan_dirs + [f for f in root_files if f.endswith(".png")],
                              table_dirs=scan_dirs + [f for f in root_files if f.endswith(".csv")],
                              expected_sections=expected, exclude=tuple(f"{e}/" for e in exclude_dirs),
                              rendered=stats)
    write_manifest(manifest, root / MANIFEST)
    return {"path": str(root / output), "n_figures": len(stats["figures"]), "n_sections": len(report.sections),
            "n_pages": stats["pages"], "sections": [s.title for s in report.sections], "ok": manifest["ok"],
            "problems": manifest["problems"]}
