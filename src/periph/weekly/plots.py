"""Graphiques de synthèse d'une simulation hebdomadaire (PNG), produits à partir des CSV de l'exécution.

Aucun calcul de modèle : lecture des tables `weekly/coverage/*` et `weekly/metrics/*`, écriture dans
`figures/<thème>/`. Les fichiers CSV ne sont jamais modifiés. Toute table absente est ignorée.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from periph.recovery.report import DPI, GRID, PALETTE, TEXT

FIG_DIR = "figures"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=TEXT, fontsize=11)
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(axis="y", color=GRID)
    ax.spines[["top", "right"]].set_visible(False)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    _plt().close(fig)
    return path


def _read(root: Path, name: str) -> pd.DataFrame | None:
    p = root / name
    return pd.read_csv(p, encoding="utf-8-sig") if p.exists() else None


def coverage_figures(root: Path) -> list[Path]:
    """Semaines admissibles / utilisées / exclues par année et distribution des poids."""
    plt = _plt()
    out: list[Path] = []
    st = _read(root, "weekly/coverage/week_status_by_year.csv")
    if st is not None and len(st):
        for a, g in st.groupby("approach"):
            fig, ax = plt.subplots(figsize=(8, 4.2))
            x = np.arange(len(g))
            series = [("admissibles avant reconstruction", g["admissible_before_reconstruction"]),
                      ("utilisées (apprentissage)", g["used_for_training"]),
                      ("dont reconstruites", g["used_reconstructed"])]
            if "legacy_usable" in g:
                series.append(("utilisables, règle historique D19", g["legacy_usable"]))
            width = 0.8 / len(series)
            for i, (lab, vals) in enumerate(series):
                ax.bar(x + i * width - 0.4 + width / 2, vals, width * 0.92, color=PALETTE[i % len(PALETTE)],
                       label=lab)
            ax.plot(x, g["n_unit_weeks"], "k_", markersize=18, label="unités-semaines")
            ax.set_xticks(x, g["iso_year"].astype(int))
            _axes(ax, f"Statut des unités-semaines — approche {a}", "année ISO", "unités-semaines")
            ax.legend(fontsize=8, frameon=False)
            out.append(_save(fig, root / FIG_DIR / "1_couverture" / f"statut_semaines_{a}.png"))
    rs = _read(root, "weekly/coverage/exclusion_reasons_by_year.csv")
    if rs is not None and len(rs):
        for a, g in rs.groupby("approach"):
            tot = g.groupby("reason")["n"].sum().sort_values()
            fig, ax = plt.subplots(figsize=(8, 0.4 * len(tot) + 1.5))
            ax.barh(tot.index, tot.to_numpy(), color=PALETTE[0])
            _axes(ax, f"Motifs d'utilisation / d'exclusion — approche {a}", "unités-semaines", "")
            ax.grid(axis="x", color=GRID)
            out.append(_save(fig, root / FIG_DIR / "1_couverture" / f"motifs_{a}.png"))
    pol = root / "weekly/coverage/unit_weeks_policy.parquet"
    if pol.exists():
        t = pd.read_parquet(pol, columns=["approach", "train_ok", "reconstructed", "weight", "estimated_error"])
        t = t[t["train_ok"] & t["reconstructed"]]
        if len(t):
            fig, axs = plt.subplots(1, 2, figsize=(10, 4))
            for i, (a, g) in enumerate(t.groupby("approach")):
                axs[0].hist(g["weight"], bins=20, alpha=0.7, color=PALETTE[i], label=a)
                e = g["estimated_error"].dropna()
                if len(e):
                    axs[1].hist(e, bins=30, alpha=0.7, color=PALETTE[i], label=a)
            _axes(axs[0], "Poids des semaines reconstruites retenues", "poids", "unités-semaines")
            _axes(axs[1], "Erreur hebdomadaire estimée (proxy)", "points de k", "unités-semaines")
            for ax in axs:
                ax.legend(fontsize=8, frameon=False)
            out.append(_save(fig, root / FIG_DIR / "2_reconstruction" / "poids_et_erreurs.png"))
    mu = _read(root, "weekly/coverage/reconstruction_method_usage.csv")
    if mu is not None and {"method", "n_cells", "unit"}.issubset(mu.columns):
        for unit, g in mu.groupby("unit"):
            piv = g.pivot_table(index="gap_class", columns="method", values="n_cells", aggfunc="sum", fill_value=0)
            fig, ax = plt.subplots(figsize=(9, 0.45 * len(piv) + 2))
            left = np.zeros(len(piv))
            for i, m in enumerate(piv.columns):
                ax.barh(piv.index.astype(str), piv[m].to_numpy(), left=left, color=PALETTE[i % len(PALETTE)],
                        label=str(m))
                left += piv[m].to_numpy()
            _axes(ax, f"Méthodes de reconstruction par type de trou ({unit})", "effectif", "")
            ax.grid(axis="x", color=GRID)
            ax.legend(fontsize=7, frameon=False, ncol=2)
            out.append(_save(fig, root / FIG_DIR / "2_reconstruction" / f"methodes_{unit}.png"))
    return out


def forecast_figures(root: Path) -> list[Path]:
    """MAE par horizon (meilleure méthode par stratégie) et par maille."""
    plt = _plt()
    out: list[Path] = []
    h = _read(root, "weekly/metrics/weekly_by_horizon.csv")
    if h is not None and len(h):
        h = h[h["target_iso_year"].astype(str) == "all"]
        for a, g in h.groupby("approach"):
            fig, ax = plt.subplots(figsize=(8, 4.2))
            for i, (st, gs) in enumerate(g.groupby("strategy")):
                best = gs.groupby("method")["mae"].mean().idxmin()
                b = gs[gs["method"] == best].sort_values("horizon_weeks")
                ax.plot(b["horizon_weeks"], b["mae"], marker="o", color=PALETTE[i % len(PALETTE)],
                        label=f"{st} ({best})")
            _axes(ax, f"Maille hebdomadaire — approche {a}", "horizon (semaines)", "MAE (points de k)")
            ax.legend(fontsize=8, frameon=False)
            out.append(_save(fig, root / FIG_DIR / "3_prevision" / f"mae_horizon_{a}.png"))
    c = _read(root, "weekly/metrics/cells.csv")
    if c is not None and len(c):
        c = c[c["breakdown"] == "overall"]
        for gran, g in c.groupby("granularity"):
            best = g.loc[g.groupby(["approach", "strategy", "horizon_group"])["mae"].idxmin()]
            fig, ax = plt.subplots(figsize=(8, 4.2))
            for i, ((a, st), gs) in enumerate(best.groupby(["approach", "strategy"])):
                ax.plot(gs["horizon_group"].astype(str), gs["mae"], marker="o", color=PALETTE[i % len(PALETTE)],
                        label=f"{a} / {st}")
            _axes(ax, f"Maille {'horaire' if gran == 'hour' else 'journalière'} par tronçon",
                  "groupe d'horizon", "MAE (points de k)")
            ax.legend(fontsize=8, frameon=False)
            out.append(_save(fig, root / FIG_DIR / "3_prevision" / f"mae_cellules_{gran}.png"))
    return out


def weekly_figures(root: Path | str) -> list[Path]:
    """Tous les graphiques de synthèse disponibles pour le dossier d'exécution `root`."""
    root = Path(root)
    return coverage_figures(root) + forecast_figures(root)
