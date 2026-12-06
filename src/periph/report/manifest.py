"""Contrôle d'exhaustivité d'un rapport (D29) : tout ce qui a été produit doit figurer dans le PDF.

Le manifeste recense les sections attendues et produites, les figures PNG présentes sur le disque et celles
intégrées au PDF, les tableaux CSV produits et ceux reproduits ou synthétisés, les analyses indisponibles et
leurs motifs. Toute figure ou table produite mais absente du document est une omission signalée (jamais une
exclusion silencieuse) ; `ok` est faux s'il en existe une.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from periph.report.document import Report


def _rel(paths, root: Path) -> set[str]:
    return {Path(p).relative_to(root).as_posix() for p in paths}


def scan(root: Path, dirs: list[str], pattern: str, exclude: tuple[str, ...] = ()) -> set[str]:
    out: set[str] = set()
    for d in dirs:
        base = root / d
        if base.is_file() and base.match(pattern):
            out.add(Path(d).as_posix())
        elif base.is_dir():
            out |= {p for p in _rel(base.rglob(pattern), root) if not any(p.startswith(e) for e in exclude)}
    return out


def build_manifest(report: Report, root: Path, *, figure_dirs: list[str], table_dirs: list[str],
                   expected_sections: list[tuple[str, str]], exclude: tuple[str, ...] = (),
                   rendered: dict | None = None) -> dict:
    """Manifeste d'exhaustivité ; `rendered` : statistiques du rendu PDF (figures effectivement dessinées)."""
    embedded_figs = [b.path for _, b in report.blocks("figure")]
    table_blocks = [b for _, b in report.blocks("table")]
    reproduced = {b.path for b in table_blocks if b.path and not b.meta.get("synthesis")}
    synthesized = {b.path for b in table_blocks if b.path and b.meta.get("synthesis")}
    for _, b in report.blocks():
        synthesized |= set(b.meta.get("sources", []))
    disk_figs = scan(root, figure_dirs, "*.png", exclude)
    disk_tables = scan(root, table_dirs, "*.csv", exclude)
    in_pdf = set(rendered["figures"]) if rendered else set(embedded_figs)
    missing_figs = sorted(disk_figs - in_pdf)
    missing_tables = sorted(disk_tables - reproduced - synthesized)
    present = {s.key: s for _, s in report.all_sections()}
    sections = [{"key": k, "title": t, "generated": k in present,
                 "status": present[k].status if k in present else "missing",
                 "message": present[k].message if k in present else "section attendue non produite"}
                for k, t in expected_sections]
    unavailable = [{"section": s.title, "analysis": b.text, "reason": b.meta.get("reason", "")}
                   for s, b in report.blocks("unavailable")]
    synth = [{"table": b.text, "source": b.path, "rows_in_source": b.meta.get("n_rows_source"),
              "rows_in_pdf": len(b.rows), "method": b.meta.get("synthesis", "")}
             for b in table_blocks if b.meta.get("synthesis")]
    problems = []
    problems += [f"figure produite non intégrée au PDF : {f}" for f in missing_figs]
    problems += [f"tableau produit ni reproduit ni synthétisé : {t}" for t in missing_tables]
    problems += [f"section {s['key']} : {s['status']} ({s['message']})" for s in sections if s["status"] != "generated"]
    if rendered:
        problems += [f"figure référencée mais absente du disque : {f}" for f in rendered.get("missing_figures", [])]
        dup = len(embedded_figs) - len(set(embedded_figs))
        if dup:
            problems.append(f"{dup} figure(s) intégrée(s) plusieurs fois")
    return {
        "ok": not problems,
        "problems": problems,
        "sections": sections,
        "n_figures_on_disk": len(disk_figs), "n_figures_in_pdf": len(in_pdf & disk_figs) if disk_figs else len(in_pdf),
        "n_figure_blocks": len(embedded_figs),
        "n_tables_in_pdf": len(table_blocks), "n_csv_on_disk": len(disk_tables),
        "n_csv_reproduced": len(disk_tables & reproduced), "n_csv_synthesized": len(disk_tables & (synthesized - reproduced)),
        "figures_on_disk": sorted(disk_figs), "figures_in_pdf": sorted(in_pdf),
        "missing_figures": missing_figs, "tables_not_in_pdf": missing_tables,
        "synthesized_tables": synth, "unavailable_analyses": unavailable,
        "pages": rendered.get("pages") if rendered else None,
    }


def write_manifest(manifest: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    rows = ([{"type": "omission", "item": p} for p in manifest["problems"]]
            + [{"type": "indisponible", "item": f"{u['section']} — {u['analysis']}", "detail": u["reason"]}
               for u in manifest["unavailable_analyses"]])
    pd.DataFrame(rows, columns=["type", "item", "detail"]).to_csv(path.with_suffix(".csv"), index=False,
                                                                  encoding="utf-8-sig")
    return path


def manifest_annex(report: Report, manifest: dict) -> None:
    """Annexe « contrôle d'exhaustivité » : synthèse du manifeste (avant rendu, sans omission de rendu)."""
    s = report.section("manifeste", "Contrôle d'exhaustivité du rapport", annex=True)
    s.p("Ce contrôle automatique compare les figures et tableaux produits par l'analyse (fichiers présents sur le "
        "disque) avec ceux intégrés au présent document. Toute différence est listée comme omission. Les analyses "
        "qui n'ont pas pu être réalisées sont recensées avec leur motif.")
    s.kv({"Sections attendues": len(manifest["sections"]),
          "Sections produites": sum(x["status"] == "generated" for x in manifest["sections"]),
          "Figures PNG sur le disque": manifest["n_figures_on_disk"],
          "Figures intégrées au document": manifest["n_figure_blocks"],
          "Tableaux dans le document": manifest["n_tables_in_pdf"],
          "Fichiers CSV produits": manifest["n_csv_on_disk"],
          "dont reproduits intégralement": manifest["n_csv_reproduced"],
          "dont synthétisés": manifest["n_csv_synthesized"],
          "Analyses indisponibles": len(manifest["unavailable_analyses"]),
          "Omissions détectées": len(manifest["problems"])}, "Bilan du contrôle d'exhaustivité")
    if manifest["problems"]:
        s.table(pd.DataFrame({"omission": manifest["problems"]}), "Omissions détectées")
    else:
        s.p("Aucune omission : toutes les figures produites sont intégrées et chaque CSV est reproduit ou synthétisé.")
    if manifest["unavailable_analyses"]:
        s.table(pd.DataFrame(manifest["unavailable_analyses"]).rename(
            columns={"section": "Section", "analysis": "Analyse", "reason": "Motif"}),
            "Analyses indisponibles et motifs")
    if manifest["synthesized_tables"]:
        s.table(pd.DataFrame(manifest["synthesized_tables"]).rename(columns={
            "table": "Tableau", "source": "Fichier source", "rows_in_source": "lignes (source)",
            "rows_in_pdf": "lignes (PDF)", "method": "Méthode de synthèse"}),
            "Tableaux volumineux : méthode de synthèse", index_columns=0)
    sec = pd.DataFrame(manifest["sections"])[["key", "title", "status"]].rename(
        columns={"key": "Clé", "title": "Section attendue", "status": "Statut"})
    s.table(sec, "Sections attendues et statut")
