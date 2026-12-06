"""Graphiques réutilisés par les sections (couleurs et conventions de `periph.report.style`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S


def period_text(an) -> str:
    w = an.art.weekly
    ys = list(w.validation_years)
    return f"années ISO de validation {ys[0]}–{ys[-1]}" if len(ys) > 1 else f"année ISO de validation {ys[0]}"


def heatmap(ax, mat: np.ndarray, xlabels, ylabels, cbar_label: str, cmap: str = S.CMAP_SEQ, center: float | None = None,
            annotate: bool = False, fmt: str = "{:.2f}", vmin=None, vmax=None, xstep: int = 1, ystep: int = 1):
    import matplotlib.colors as mc
    m = np.asarray(mat, dtype="float64")
    norm = None
    if center is not None:
        finite = m[np.isfinite(m)]
        span = float(np.nanmax(np.abs(finite - center))) if finite.size else 1.0
        norm = mc.TwoSlopeNorm(vcenter=center, vmin=center - (span or 1), vmax=center + (span or 1))
    im = ax.imshow(m, aspect="auto", cmap=cmap, norm=norm, vmin=None if norm else vmin, vmax=None if norm else vmax,
                   interpolation="nearest")
    xl = [str(x) for x in list(xlabels)[::xstep]]
    long_ = sum(len(x) for x in xl) * 5.5 > ax.get_position().width * ax.figure.get_figwidth() * 72
    ax.set_xticks(np.arange(0, len(xlabels), xstep), xl, rotation=30 if long_ else 0, ha="right" if long_ else "center")
    ax.set_yticks(np.arange(0, len(ylabels), ystep), [str(y) for y in list(ylabels)[::ystep]])
    ax.grid(False)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(cbar_label)
    if annotate and m.size <= 400:
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if np.isfinite(m[i, j]):
                    ax.text(j, i, fmt.format(m[i, j]), ha="center", va="center", fontsize=6,
                            color="white" if norm is None and m[i, j] < np.nanmean(m) else "black")
    return im


def grouped_bars(ax, categories: list[str], series: dict[str, np.ndarray], colors: dict[str, str] | None = None,
                 horizontal: bool = False, values: bool = False, fmt: str = "{:.2f}"):
    n = len(series)
    x = np.arange(len(categories))
    width = 0.8 / max(n, 1)
    for i, (lab, vals) in enumerate(series.items()):
        pos = x - 0.4 + width * (i + 0.5)
        c = (colors or {}).get(lab)
        bars = (ax.barh if horizontal else ax.bar)(pos, np.asarray(vals, dtype=float), width * 0.92, label=lab, color=c)
        if values:
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    if horizontal:
                        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, " " + fmt.format(v), va="center", fontsize=6)
                    else:
                        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v), ha="center",
                                va="bottom", fontsize=6)
    if horizontal:
        ax.set_yticks(x, categories)
    else:
        ax.set_xticks(x, categories)


def ring_diagram(ax, frame: pd.DataFrame, value: str, cbar_label: str, cmap: str = S.CMAP_SEQ,
                 categorical: dict | None = None, center: float | None = None, vmin: float | None = None,
                 vmax: float | None = None):
    """Anneaux topologiques : PI à l'intérieur, PE à l'extérieur ; un secteur par tronçon dans l'ordre `position`.

    Représentation topologique (ordre amont -> aval), pas géographique : les angles sont uniformes.
    """
    import matplotlib.colors as mc
    from matplotlib.patches import Wedge
    ax.set_aspect("equal")
    ax.axis("off")
    radius = {"PI": (0.55, 0.78), "PE": (0.82, 1.05)}
    vals = frame[value]
    norm = None
    cm = None
    if categorical is None:
        finite = vals[np.isfinite(vals.astype(float))].astype(float)
        if center is not None and len(finite):
            span = float(np.max(np.abs(finite - center))) or 1.0
            if vmin is not None and vmax is not None:
                span = max(abs(vmin - center), abs(vmax - center)) or 1.0
            norm = mc.TwoSlopeNorm(vcenter=center, vmin=center - span, vmax=center + span)
        else:
            lo = vmin if vmin is not None else (float(finite.min()) if len(finite) else 0)
            hi = vmax if vmax is not None else (float(finite.max()) if len(finite) else 1)
            norm = mc.Normalize(vmin=lo, vmax=hi)
        import matplotlib
        cm = matplotlib.colormaps[cmap]
    for d, g in frame.groupby("direction"):
        if d not in radius:
            continue
        r0, r1 = radius[d]
        n = int(g["ring_size"].iloc[0]) if "ring_size" in g else len(g)
        sign = 1 if d == "PE" else -1      # PE et PI circulent en sens opposés
        for _, row in g.iterrows():
            a0 = 90 + sign * 360 * row["position"] / n
            a1 = 90 + sign * 360 * (row["position"] + 1) / n
            lo, hi = sorted((a0, a1))
            v = row[value]
            if categorical is not None:
                color = categorical.get(v, "#dddddd")
            else:
                color = cm(norm(float(v))) if pd.notna(v) and np.isfinite(float(v)) else "#eeeeee"
            ax.add_patch(Wedge((0, 0), r1, lo, hi, width=r1 - r0, facecolor=color, edgecolor="white", linewidth=0.3))
        ax.text(0, (r0 + r1) / 2 if d == "PE" else (r0 + r1) / 2, "", ha="center")
    ax.text(0, 0.06, "PI (intérieur)", ha="center", fontsize=7, color=S.DIRECTION["PI"])
    ax.text(0, -0.08, "PE (extérieur)", ha="center", fontsize=7, color=S.DIRECTION["PE"])
    ax.annotate("position 0", xy=(0, 1.07), ha="center", fontsize=6, color="#555555")
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.12, 1.15)
    if categorical is None:
        import matplotlib.cm as mcm
        sm = mcm.ScalarMappable(norm=norm, cmap=cm)
        cb = ax.figure.colorbar(sm, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label(cbar_label)
    else:
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=c, label=l) for l, c in categorical.items()], loc="lower center",
                  bbox_to_anchor=(0.5, -0.12), ncol=min(3, len(categorical)), fontsize=6.5)


def method_label(strategy: str, method: str) -> str:
    return f"{strategy} · {method}"


def horizon_sort_key(h) -> tuple:
    """Ordre numérique des groupes d'horizon : annual en premier, puis 1, 4, 13 (jamais lexicographique)."""
    s = str(h)
    return (0, 0) if s == "annual" else (1, int(s)) if s.isdigit() else (2, s)
