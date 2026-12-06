"""Convention graphique de la campagne (reprend `periph.report.style`).

- Sens : PI violet, PE sarcelle (style du projet) ; approche cercle trait plein, tronçon tirets.
- Années : années comparatives en couleurs qualitatives fixes (ordre chronologique, jamais recyclées) ; années
  candidates atypiques (2020, 2021 par défaut) en gris, tirets.
- Données brutes / normalisées / résiduelles : toujours nommées dans le titre et l'axe des ordonnées.
- Cartes thermiques : séquentielle (viridis) pour des effectifs ou distances, divergente centrée sur 0 (RdBu_r)
  pour des corrélations ou des écarts. Une seule échelle d'ordonnées par panneau.
"""
from __future__ import annotations

import numpy as np

from periph.report import style as S

YEAR_QUAL = ["#1f5fbf", "#e8731a", "#1a9e5c", "#c92a2a", "#6741d9", "#8f5a00", "#0b7285", "#a61e4d"]
ATYPICAL_GREYS = ["#9a9a9a", "#5f5f5f", "#bdbdbd"]
SMOOTHER = ["#111111", "#1f5fbf", "#e8731a", "#1a9e5c", "#c92a2a", "#6741d9", "#8f5a00", "#0b7285"]
MONTH_TICKS = [(1, "janv."), (5, "févr."), (9, "mars"), (14, "avr."), (18, "mai"), (22, "juin"), (27, "juil."),
               (31, "août"), (36, "sept."), (40, "oct."), (44, "nov."), (49, "déc.")]


def year_styles(years: list[int], atypical: list[int]) -> dict[int, dict]:
    out, qi, gi = {}, 0, 0
    for y in sorted(years):
        if y in atypical:
            out[y] = {"color": ATYPICAL_GREYS[gi % len(ATYPICAL_GREYS)], "ls": "--", "lw": 1.0}
            gi += 1
        else:
            out[y] = {"color": YEAR_QUAL[qi % len(YEAR_QUAL)], "ls": "-", "lw": 1.3}
            qi += 1
    return out


def direction_color(d: str) -> str:
    return S.DIRECTION.get(d, "#555555")


def week_axis(ax) -> None:
    ax.set_xlim(0.5, 53.5)
    ax.set_xticks([w for w, _ in MONTH_TICKS], [f"{w}\n{m}" for w, m in MONTH_TICKS], fontsize=6.5)


def heatmap(ax, mat: np.ndarray, xlabels, ylabels, cbar_label: str, diverging: bool = True, vmin=None, vmax=None,
            annotate: bool = False, fmt: str = "{:.2f}", fontsize: float = 6.0):
    m = np.asarray(mat, dtype="float64")
    if diverging:
        lim = vmax if vmax is not None else (np.nanmax(np.abs(m)) if np.isfinite(m).any() else 1)
        im = ax.imshow(m, cmap=S.CMAP_DIV, vmin=-lim if vmin is None else vmin, vmax=lim, aspect="auto",
                       interpolation="nearest")
    else:
        im = ax.imshow(m, cmap=S.CMAP_SEQ, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    if xlabels is not None:
        ax.set_xticks(range(len(xlabels)), [str(x) for x in xlabels], fontsize=fontsize)
    if ylabels is not None:
        ax.set_yticks(range(len(ylabels)), [str(y) for y in ylabels], fontsize=fontsize)
    ax.grid(False)
    if annotate:
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if np.isfinite(m[i, j]):
                    ax.text(j, i, fmt.format(m[i, j]), ha="center", va="center", fontsize=fontsize,
                            color="white" if diverging and abs(m[i, j]) > 0.6 * (np.nanmax(np.abs(m)) or 1) else "#222222")
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label(cbar_label, fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    return im


def errorbars(ax, x, mean, lo, hi, color, label, marker="o", offset=0.0, ms=4):
    x = np.asarray(x, dtype="float64") + offset
    mean, lo, hi = (np.asarray(v, dtype="float64") for v in (mean, lo, hi))
    yerr = np.vstack([mean - lo, hi - mean])
    yerr = np.where(np.isfinite(yerr), np.maximum(yerr, 0), 0)
    ax.errorbar(x, mean, yerr=yerr, fmt=marker, color=color, ms=ms, lw=1.0, capsize=2, label=label)
