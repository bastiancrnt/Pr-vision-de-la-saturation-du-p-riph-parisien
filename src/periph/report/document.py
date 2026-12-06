"""Modèle de document scientifique, indépendant du format de sortie et sérialisable en JSON.

Un rapport est une suite de sections (numérotées 1, 2, ...) puis d'annexes (A, B, ...). Une section contient des
blocs : sous-titres, paragraphes, listes, tableaux, figures, notes et analyses indisponibles. La numérotation des
sous-sections, figures et tableaux est attribuée au rendu, dans l'ordre du document ; un texte peut renvoyer à une
figure ou un tableau par son étiquette (`[[fig:etiquette]]`, `[[tab:etiquette]]`).

Les tableaux sont stockés déjà formatés (chaînes) : le document se régénère sans recalcul (`Report.load`).
Les chemins des figures et des CSV sources sont relatifs à la racine du dossier de résultats.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

REF = re.compile(r"\[\[(fig|tab):([^\]]+)\]\]")


@dataclass
class Block:
    kind: str                                   # heading | paragraph | bullets | table | figure | note | unavailable
    text: str = ""                              # texte, légende (tableau, figure) ou titre (heading)
    level: int = 2                              # heading : 2 = sous-section, 3 = sous-sous-section
    items: list[str] = field(default_factory=list)
    path: str = ""                              # figure : PNG ; tableau : CSV source (relatif à la racine)
    columns: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    label: str = ""                             # étiquette de renvoi
    meta: dict[str, Any] = field(default_factory=dict)   # synthesis, sources, width, n_rows_source, reason...


@dataclass
class Section:
    key: str
    title: str
    blocks: list[Block] = field(default_factory=list)
    status: str = "generated"                   # generated | unavailable | error
    message: str = ""

    # ------------------------------------------------------------------ construction
    def heading(self, title: str, level: int = 2) -> None:
        self.blocks.append(Block("heading", title, level=level))

    def p(self, text: str) -> None:
        if text and text.strip():
            self.blocks.append(Block("paragraph", text.strip()))

    def bullets(self, items: list[str]) -> None:
        items = [i for i in items if i]
        if items:
            self.blocks.append(Block("bullets", items=list(items)))

    def note(self, text: str) -> None:
        self.blocks.append(Block("note", text))

    def unavailable(self, what: str, reason: str) -> None:
        """Analyse demandée mais impossible : signalée explicitement dans le rapport et le manifeste."""
        self.blocks.append(Block("unavailable", what, meta={"reason": reason}))

    def figure(self, path: str | Path, caption: str, label: str = "", width: float = 1.0) -> None:
        self.blocks.append(Block("figure", caption, path=Path(path).as_posix(), label=label, meta={"width": width}))

    def table(self, df: pd.DataFrame, caption: str, *, source: str | Path | None = None, label: str = "",
              formats: dict[str, str | Callable] | None = None, max_rows: int | None = None,
              synthesis: str = "", sources: list[str] | None = None, index_columns: int = 1) -> None:
        """Tableau formaté. `max_rows` : au-delà, le tableau est tronqué et `synthesis` doit décrire la synthèse.

        `source` : CSV dont le tableau est la copie intégrale ou une synthèse ; `sources` : autres fichiers résumés.
        """
        n = len(df)
        shown = df if max_rows is None or n <= max_rows else df.head(max_rows)
        if max_rows is not None and n > max_rows and not synthesis:
            synthesis = f"{max_rows} premières lignes sur {n} (ordre du tableau) ; tableau complet dans le CSV."
        cols, rows = format_frame(shown, formats or {})
        meta = {"n_rows_source": int(n), "synthesis": synthesis, "index_columns": index_columns}
        if sources:
            meta["sources"] = [Path(s).as_posix() for s in sources]
        self.blocks.append(Block("table", caption, path=Path(source).as_posix() if source else "", columns=cols,
                                 rows=rows, label=label, meta=meta))

    def kv(self, pairs: dict[str, Any] | list[tuple[str, Any]], caption: str, *, source: str | Path | None = None,
           label: str = "", key: str = "Indicateur", value: str = "Valeur") -> None:
        items = list(pairs.items()) if isinstance(pairs, dict) else list(pairs)
        df = pd.DataFrame({key: [k for k, _ in items], value: [fmt_value(v) for _, v in items]})
        self.table(df, caption, source=source, label=label)


@dataclass
class Report:
    title: str
    subtitle: str = ""
    cover: list[tuple[str, str]] = field(default_factory=list)   # couples (libellé, valeur) de la page de garde
    sections: list[Section] = field(default_factory=list)
    annexes: list[Section] = field(default_factory=list)
    author: str = "Pipeline periph (généré automatiquement)"

    def section(self, key: str, title: str, annex: bool = False) -> Section:
        s = Section(key, title)
        (self.annexes if annex else self.sections).append(s)
        return s

    def all_sections(self) -> list[tuple[str, Section]]:
        """(numéro affiché, section) : 1, 2, ... puis A, B, ..."""
        out = [(str(i + 1), s) for i, s in enumerate(self.sections)]
        out += [(chr(ord("A") + i), s) for i, s in enumerate(self.annexes)]
        return out

    def blocks(self, kind: str | None = None):
        for _, s in self.all_sections():
            for b in s.blocks:
                if kind is None or b.kind == kind:
                    yield s, b

    def numbering(self) -> dict[str, int]:
        """Numéros des figures et tableaux, dans l'ordre du document (clés `fig:x`, `tab:x`, `#fig:i`)."""
        out: dict[str, int] = {}
        nf = nt = 0
        for i, (_, b) in enumerate(self.blocks()):
            if b.kind == "figure":
                nf += 1
                out[f"#fig:{i}"] = nf
                if b.label:
                    out[f"fig:{b.label}"] = nf
            elif b.kind == "table":
                nt += 1
                out[f"#tab:{i}"] = nt
                if b.label:
                    out[f"tab:{b.label}"] = nt
        return out

    def resolve(self, text: str, numbers: dict[str, int]) -> str:
        def rep(m: re.Match) -> str:
            kind, label = m.group(1), m.group(2)
            n = numbers.get(f"{kind}:{label}")
            word = "figure" if kind == "fig" else "tableau"
            return f"{word} {n}" if n else f"{word} (non produit)"
        return REF.sub(rep, text)

    # ------------------------------------------------------------------ sérialisation
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> "Report":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        def sec(x: dict) -> Section:
            return Section(x["key"], x["title"], [Block(**b) for b in x["blocks"]], x.get("status", "generated"),
                           x.get("message", ""))
        return cls(d["title"], d.get("subtitle", ""), [tuple(c) for c in d.get("cover", [])],
                   [sec(s) for s in d["sections"]], [sec(s) for s in d.get("annexes", [])],
                   d.get("author", ""))


# --------------------------------------------------------------------------- formatage
def fmt_value(v: Any, digits: int = 3) -> str:
    """Valeur lisible : entiers avec séparateur fin, flottants à `digits` chiffres significatifs utiles."""
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "oui" if v else "non"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}".replace(",", " ")
    if isinstance(v, (float, np.floating)):
        if not math.isfinite(float(v)):
            return "" if math.isnan(float(v)) else ("+inf" if v > 0 else "-inf")
        x = float(v)
        if x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e7):
            return f"{x:.2e}"
        if x == int(x) and abs(x) >= 1000:
            return f"{int(x):,}".replace(",", " ")
        return f"{x:.{digits}f}"
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d") if v == v.normalize() else v.strftime("%Y-%m-%d %H:%M")
    if isinstance(v, (list, tuple)):
        return ", ".join(fmt_value(x, digits) for x in v)
    if isinstance(v, dict):
        return "; ".join(f"{k}: {fmt_value(x, digits)}" for k, x in v.items())
    return str(v)


def pct(v: Any, digits: int = 1) -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return ""
    return "" if not math.isfinite(x) else f"{100 * x:.{digits}f} %"


FORMATTERS: dict[str, Callable[[Any], str]] = {
    "pct": pct, "pct0": lambda v: pct(v, 0), "pct2": lambda v: pct(v, 2),
    "int": lambda v: fmt_value(int(v)) if pd.notna(v) else "",
    "f1": lambda v: fmt_value(v, 1), "f2": lambda v: fmt_value(v, 2), "f3": lambda v: fmt_value(v, 3),
    "f4": lambda v: fmt_value(v, 4), "e": lambda v: f"{float(v):.2e}" if pd.notna(v) else "",
    "date": lambda v: pd.Timestamp(v).strftime("%Y-%m-%d") if pd.notna(v) else "",
    "str": lambda v: "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v),
}


def format_frame(df: pd.DataFrame, formats: dict[str, str | Callable]) -> tuple[list[str], list[list[str]]]:
    """Colonnes et lignes formatées ; `formats` : nom de colonne -> clé de FORMATTERS ou fonction."""
    df = df.reset_index(drop=True)
    cols = [str(c) for c in df.columns]
    funcs = []
    for c in df.columns:
        f = formats.get(c, formats.get(str(c)))
        funcs.append(FORMATTERS[f] if isinstance(f, str) else (f or fmt_value))
    rows = [[funcs[j](v) for j, v in enumerate(row)] for row in df.itertuples(index=False, name=None)]
    return cols, rows
