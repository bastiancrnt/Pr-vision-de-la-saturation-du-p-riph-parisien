"""Couleurs et mise en forme communes des graphiques des rapports (cohérentes dans tout le document).

Stratégies : A bleu, B orange, C vert, oracles gris, observations noir. Sens : PI violet, PE sarcelle.
Approches spatiales : cercle trait plein, tronçon tirets. Plusieurs méthodes d'une même stratégie : nuances
de la couleur de la stratégie (du plus foncé au plus clair), ordre stable.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

STRATEGY = {"A": "#1f5fbf", "B": "#e8731a", "C": "#1a9e5c", "oracle": "#7f7f7f", "observed": "#111111"}
DIRECTION = {"PI": "#7b3fa0", "PE": "#13868f"}
APPROACH_STYLE = {"ring": "-", "segment": "--"}
APPROACH_LABEL = {"ring": "cercle", "segment": "tronçon"}
STRATEGY_LABEL = {"A": "A — prévision annuelle initiale", "B": "B — correction hebdomadaire de A",
                  "C": "C — prévision indépendante réajustée", "oracle": "oracle"}
NEUTRAL = ["#4c4c4c", "#8c8c8c", "#b5b5b5"]
TEXT = "#222222"
GRID = "#e3e3e3"
DPI = 150
FULL_WIDTH = 7.0           # pouces : largeur utile d'une page A4 portrait
CMAP_SEQ = "viridis"
CMAP_DIV = "RdBu_r"


def shades(hex_color: str, n: int) -> list[str]:
    """`n` nuances d'une couleur, du plus foncé au plus clair (méthodes d'une même stratégie)."""
    import matplotlib.colors as mc
    base = np.array(mc.to_rgb(hex_color))
    if n <= 1:
        return [mc.to_hex(base)]
    out = []
    for t in np.linspace(-0.45, 0.55, n):
        c = base * (1 + t) if t < 0 else base + (1 - base) * t
        out.append(mc.to_hex(np.clip(c, 0, 1)))
    return out


def method_colors(strategy: str, methods: list[str]) -> dict[str, str]:
    return dict(zip(methods, shades(STRATEGY.get(strategy, "#555555"), len(methods))))


def plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as _plt
    _plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": "#888888", "axes.labelcolor": TEXT,
        "text.color": TEXT, "axes.titleweight": "bold", "figure.dpi": DPI, "savefig.dpi": DPI,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    })
    return _plt


def figure(nrows: int = 1, ncols: int = 1, height: float = 3.2, width: float = FULL_WIDTH, **kw):
    p = plt()
    fig, axes = p.subplots(nrows, ncols, figsize=(width, height), squeeze=False, **kw)
    return fig, axes


def labels(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    if title:
        ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def suptitle(fig, title: str, subtitle: str = "") -> None:
    """Titre explicite (français) et sous-titre (période, effectifs), positionnés en pouces depuis le haut."""
    h = fig.get_figheight()
    fig.suptitle(title, x=0.01, y=1 - 0.06 / h, ha="left", va="top", fontsize=10.5, fontweight="bold")
    if subtitle:
        fig.text(0.01, 1 - 0.30 / h, subtitle, ha="left", va="top", fontsize=7.5, color="#555555")
        fig._periph_subtitle = True


def legend_below(fig, axes_or_handles=None, ncol: int = 4) -> None:
    """Légende commune sous les panneaux (jamais superposée aux données)."""
    handles, labels_ = [], []
    axes = axes_or_handles if axes_or_handles is not None else fig.axes
    for ax in np.ravel(axes):
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels_ and not lab.startswith("_"):
                handles.append(h)
                labels_.append(lab)
    if handles:
        fig.legend(handles, labels_, loc="lower center", ncol=min(ncol, len(handles)), frameon=False,
                   bbox_to_anchor=(0.5, 0.0))


def save(fig, path: Path, legend_rows: int = 0, top: float | None = None) -> Path:
    """Enregistre la figure (PNG) avec une marge basse pour la légende commune et une marge haute pour le titre."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h = fig.get_figheight()
    bottom = min(0.35, (0.28 + 0.17 * legend_rows) / h) if legend_rows else None
    head = 0.62 if getattr(fig, "_periph_subtitle", False) else 0.42
    rect_top = top if top is not None else (1 - head / h if fig._suptitle is not None else 1.0)
    fig.tight_layout(rect=(0, bottom or 0, 1, rect_top))
    fig.savefig(path, dpi=DPI)
    plt().close(fig)
    return path
