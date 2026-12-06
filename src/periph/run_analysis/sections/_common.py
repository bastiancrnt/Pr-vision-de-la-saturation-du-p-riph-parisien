"""Outils communs aux sections des mailles fines (journalière, horaire, spatiale, erreurs, oracles)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.run_analysis.cells import pooled


def display(an) -> dict[str, list[str]]:
    """Prévisions illustrées : A de référence (base de B), meilleure A, meilleures B et C (a posteriori)."""
    ev = an.ev
    out = {"A": [ev.base_b], "B": [], "C": []}
    for ap in ev.approaches:
        for s in ("A", "B", "C"):
            m = an.findings.get(f"{s}_best_{ap}", (None,))[0]
            if m and m not in out[s]:
                out[s].append(m)
    return out


def compare_group(an) -> str:
    """Groupe d'horizon des comparaisons A / B / C sur les mailles fines : le plus petit horizon évalué."""
    return str(min(an.cells.horizons)) if an.cells.horizons else "annual"


def fine(an, granularity: str, breakdown: str, group: str | None = None, by_year: bool = False,
         all_methods: bool = False) -> pd.DataFrame:
    """Métriques regroupées (années cumulées) des prévisions illustrées et des oracles, même ensemble de cellules.

    Dans un groupe d'horizon, toutes les prévisions (A, B, C, oracles) sont évaluées sur les mêmes cellules.
    """
    g = group or compare_group(an)
    s = an.cells.sums
    s = s[(s["granularity"] == granularity) & (s["breakdown"] == breakdown) & (s["horizon_group"] == g)]
    if not all_methods:
        disp = display(an)
        keep = s["strategy"].eq("oracle")
        for st_, ms in disp.items():
            keep |= s["strategy"].eq(st_) & s["method"].isin(ms)
        s = s[keep]
    by = ["approach", "strategy", "method", "group"] + (["target_iso_year"] if by_year else [])
    out = pooled(s, by)
    out["label"] = out["strategy"].where(out["strategy"] != "oracle", "oracle") + " " + out["method"].astype(str)
    return out


def colors(labels) -> dict[str, str]:
    """Couleur par prévision : stratégie (nuances si plusieurs méthodes), oracles en gris."""
    labels = sorted(set(labels), key=lambda x: ("ABCo".find(x[0]), x))
    out = {}
    for s in ("A", "B", "C", "o"):
        ls = [l for l in labels if l[0] == s]
        base = S.STRATEGY["oracle"] if s == "o" else S.STRATEGY[s]
        out.update(dict(zip(ls, S.shades(base, len(ls)))))
    return out


def order_labels(labels) -> list[str]:
    return sorted(set(labels), key=lambda x: ("ABCo".find(x[0]), x))


def lines(ax, frame: pd.DataFrame, x: str, y: str = "mae", approach: str = "segment", style_oracle: bool = True,
          xorder: list | None = None) -> None:
    """Une courbe par prévision (approche donnée) ; oracles en pointillés."""
    cols = colors(frame["label"])
    f = frame[frame["approach"] == approach]
    for lab in order_labels(f["label"]):
        g = f[f["label"] == lab]
        if xorder is not None:
            g = g.set_index(x).reindex(xorder).reset_index()
            xs = np.arange(len(xorder))
        else:
            g = g.sort_values(x)
            xs = g[x]
        ax.plot(xs, g[y], color=cols[lab], lw=1.2, marker=".", ms=3,
                ls=":" if (style_oracle and lab.startswith("oracle")) else "-", label=lab)
    if xorder is not None:
        ax.set_xticks(np.arange(len(xorder)), [str(v) for v in xorder])


def pivot_table(frame: pd.DataFrame, col: str, order: list | None = None, value: str = "mae") -> pd.DataFrame:
    p = frame.pivot_table(index=["approach", "label"], columns=col, values=value).reset_index()
    if order is not None:
        cols = [c for c in order if c in p.columns]
        p = p[["approach", "label"] + cols]
    p["_o"] = p["label"].map(lambda x: ("ABCo".find(x[0]), x))
    return p.sort_values(["approach", "_o"]).drop(columns="_o")
