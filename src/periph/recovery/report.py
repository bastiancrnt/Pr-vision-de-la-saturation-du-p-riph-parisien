"""Écriture des résultats (CSV, PNG, Parquet) et rapport de synthèse Markdown généré automatiquement.

Le rapport ne contient que des chiffres produits par l'exécution et des rappels de méthode : aucune
interprétation n'y est rédigée à l'avance.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SUBDIRS = ["00_qualite", "01_typologie_interruptions", "02_masquages", "03_comparaison_methodes", "04_knn",
           "05_erreurs_hebdomadaires", "06_erreurs_journalieres", "07_erreurs_horaires", "08_fiabilite",
           "09_semaines_recuperables", "10_details"]
# palette catégorielle validée (ordre fixe, jamais cyclé) ; texte en encres neutres
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT = "#333333"
GRID = "#e5e5e5"
DPI = 150


class Writer:
    def __init__(self, root: Path) -> None:
        self.root = root
        for s in SUBDIRS:
            (root / s).mkdir(parents=True, exist_ok=True)
        self.saved: list[Path] = []
        self.md: list[str] = []

    def csv(self, df: pd.DataFrame, sub: str, name: str) -> Path | None:
        if df is None or df.empty:
            return None
        p = self.root / sub / f"{name}.csv"
        df.to_csv(p, index=False, encoding="utf-8-sig", float_format="%.5g")
        self.saved.append(p)
        return p

    def parquet(self, df: pd.DataFrame, name: str) -> Path | None:
        if df is None or df.empty:
            return None
        p = self.root / "10_details" / f"{name}.parquet"
        _parquet_safe(df).to_parquet(p, index=False, compression="zstd")
        self.saved.append(p)
        return p

    def json(self, obj, sub: str, name: str) -> None:
        p = self.root / sub / f"{name}.json"
        p.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        self.saved.append(p)

    def fig(self, fig, sub: str, name: str) -> None:
        p = self.root / sub / f"{name}.png"
        fig.savefig(p, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        self.saved.append(p)

    # --------------------------------------------------------------- markdown
    def h(self, title: str, level: int = 2) -> None:
        self.md += ["", "#" * level + " " + title, ""]

    def p(self, text: str) -> None:
        self.md += [text, ""]

    def table(self, df: pd.DataFrame, max_rows: int = 30, floatfmt: str = "{:.3f}") -> None:
        if df is None or df.empty:
            self.md += ["_(aucune donnée)_", ""]
            return
        d = df.head(max_rows).copy()
        for c in d.columns:
            if pd.api.types.is_float_dtype(d[c]):
                d[c] = d[c].map(lambda x: "" if pd.isna(x) else floatfmt.format(x))
        cols = [str(c) for c in d.columns]
        self.md.append("| " + " | ".join(cols) + " |")
        self.md.append("|" + "|".join("---" for _ in cols) + "|")
        for row in d.astype(str).itertuples(index=False):
            self.md.append("| " + " | ".join(row) + " |")
        if len(df) > max_rows:
            self.md.append(f"\n_{len(df)} lignes au total : voir le CSV._")
        self.md.append("")

    def write_markdown(self, name: str = "RAPPORT_SYNTHESE.md") -> Path:
        files = "\n".join(f"- `{p.relative_to(self.root).as_posix()}`" for p in sorted(self.saved))
        text = "\n".join(self.md) + "\n\n## Fichiers produits\n\n" + files + "\n"
        p = self.root / name
        p.write_text(text, encoding="utf-8")
        return p


def _parquet_safe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = out[c].astype(str)
        elif isinstance(out[c].dtype, pd.CategoricalDtype) and isinstance(out[c].cat.categories.dtype, pd.IntervalDtype):
            out[c] = out[c].astype(str)
        elif isinstance(out[c].dtype, pd.IntervalDtype):
            out[c] = out[c].astype(str)
    return out


def _axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT)


# ======================================================================= graphiques
def plot_usable_share(verif: pd.DataFrame, policy: pd.DataFrame | None, w: Writer, sub: str, name: str,
                      tolerances: tuple[float, ...] = ()) -> None:
    """Part de semaines utilisables par année (P1, après reconstruction actuelle, P2 si fourni)."""
    v = verif[(verif["year_convention"] == "start_year") & ~verif["truncated_weeks_excluded"]]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, approach in zip(axes, ("ring", "segment")):
        f = v[v["approach"] == approach].sort_values("year")
        series = [("P1 (règle actuelle)", f["p1_usable_share"].to_numpy()),
                  ("après reconstruction actuelle (≤ 24 h)", f["usable_after_current_reconstruction_share"].to_numpy())]
        if policy is not None and len(policy):
            pf = policy[(policy["approach"] == approach)]
            for t in tolerances:
                s = pf[pf["tolerance"] == t].set_index("start_year")["share_P2"].reindex(f["year"]).to_numpy()
                series.append((f"P2 tolérance {t}", s))
        x = np.arange(len(f))
        width = 0.8 / len(series)
        for i, (lab, vals) in enumerate(series[:len(PALETTE)]):
            ax.bar(x + i * width - 0.4 + width / 2, vals, width * 0.92, color=PALETTE[i], label=lab)
        ax.set_xticks(x, f["year"].astype(int))
        _axes(ax, f"Approche {approach}", "année (année civile du lundi, convention du pipeline)",
              "part des unités-semaines utilisables")
        ax.set_ylim(0, 1.02)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    w.fig(fig, sub, name)


def plot_gap_durations(gaps: pd.DataFrame, w: Writer) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    bins = np.unique(np.round(np.logspace(0, np.log10(max(gaps["length_h"].max(), 2)), 40)))
    for i, (d, g) in enumerate(gaps.groupby("direction")):
        ax.hist(g["length_h"], bins=bins, histtype="step", linewidth=2, color=PALETTE[i], label=d)
    ax.set_xscale("log")
    ax.set_yscale("log")
    for x in (24, 168):
        ax.axvline(x, color="#999999", linewidth=1, linestyle=":")
    _axes(ax, "Durée des interruptions (tronçons retenus, 2020-2025)", "durée (heures, échelle log)",
          "nombre d'interruptions (échelle log)")
    ax.legend(frameon=False)
    w.fig(fig, "01_typologie_interruptions", "distribution_durees_interruptions")


def plot_missing_by_month(missing_ym: pd.DataFrame, w: Writer) -> None:
    fig, ax = plt.subplots(figsize=(11, 4))
    for i, (d, g) in enumerate(missing_ym.groupby("direction")):
        x = pd.to_datetime(g["year_month"].astype(str), format="%Y%m")
        ax.plot(x, g["missing_share"], color=PALETTE[i], linewidth=2, label=d)
    _axes(ax, "Part de cellules (tronçon x heure) sans observation valide, par mois", "", "part manquante")
    ax.legend(frameon=False)
    w.fig(fig, "01_typologie_interruptions", "part_manquante_par_mois")


def plot_simultaneity(sim: pd.DataFrame, w: Writer) -> None:
    f = sim.groupby(["year", "share_bin"], observed=False)["n_hours"].sum().unstack()
    f = f.div(f.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(10, 4))
    bottom = np.zeros(len(f))
    cols = [c for c in f.columns if c != "0"]
    seq = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0f4a96"]
    for i, c in enumerate(cols):
        ax.bar(f.index.astype(str), f[c], bottom=bottom, color=seq[i % len(seq)], edgecolor="white", linewidth=1,
               label=f"{c} des tronçons du cercle")
        bottom += f[c].to_numpy()
    _axes(ax, "Heures-cercle avec au moins un tronçon manquant, selon la part manquante simultanément", "année",
          "part des heures-cercle")
    ax.legend(frameon=False, fontsize=8, ncol=3)
    w.fig(fig, "01_typologie_interruptions", "simultaneite_des_pannes")


def plot_method_heatmap(metrics: pd.DataFrame, methods: list[str], w: Writer) -> None:
    m = metrics[(metrics["scope"] == "all_cases") & metrics["method"].isin(methods)]
    piv = m.pivot_table(index="scenario", columns="method", values="mae").reindex(columns=methods)
    if piv.empty:
        return
    fig, ax = plt.subplots(figsize=(1.2 * len(methods) + 3, 0.35 * len(piv) + 2))
    im = ax.imshow(piv.to_numpy(), cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(methods)), methods, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(piv)), piv.index, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v > np.nanpercentile(piv.to_numpy(), 70) else TEXT)
    fig.colorbar(im, ax=ax, label="MAE hebdomadaire (points de k)")
    ax.set_title("MAE de la moyenne hebdomadaire par scénario (tronçons, 2020-2023, cadre historique)",
                 loc="left", fontsize=10, color=TEXT)
    w.fig(fig, "03_comparaison_methodes", "mae_hebdo_scenario_x_methode")


def plot_lines_by_bin(cond: pd.DataFrame, condition: str, methods: list[str], w: Writer, sub: str, name: str,
                      title: str, xlabel: str) -> None:
    f = cond[(cond["condition"] == condition) & (cond["period"] == "dev") & cond["method"].isin(methods)]
    if f.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 4))
    order = list(dict.fromkeys(f.sort_values("condition_value")["condition_value"]))
    for i, m in enumerate(methods[:len(PALETTE)]):
        g = f[f["method"] == m].set_index("condition_value").reindex(order)
        ax.plot(range(len(order)), g["mae"], marker="o", markersize=5, linewidth=2, color=PALETTE[i], label=m)
    ax.set_xticks(range(len(order)), order, rotation=30, ha="right", fontsize=8)
    _axes(ax, title, xlabel, "MAE hebdomadaire (points de k)")
    ax.legend(frameon=False, fontsize=8)
    w.fig(fig, sub, name)


def plot_k_comparison(screen: pd.DataFrame, w: Writer) -> None:
    f = screen[screen["method"].str.startswith("M6_")].copy()
    if f.empty:
        return
    parts = f["method"].str.split("_", expand=True)
    f["distance"], f["k"], f["agg"] = parts[1], parts[2].str[1:].astype(int), parts[3]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, agg in zip(axes, ("simple", "weighted")):
        for i, (dist, g) in enumerate(f[f["agg"] == agg].groupby("distance")):
            g = g.sort_values("k")
            ax.plot(g["k"], g["mae"], marker="o", markersize=6, linewidth=2, color=PALETTE[i], label=dist)
        _axes(ax, f"M6, moyenne {agg}", "K (nombre de semaines voisines)", "MAE hebdomadaire (criblage, dev)")
    axes[0].legend(frameon=False, title="distance")
    w.fig(fig, "04_knn", "comparaison_K_distances")


def plot_tradeoff(curves: pd.DataFrame, tolerances: tuple[float, ...], w: Writer, name: str, title: str) -> None:
    f = curves[curves["rule_tolerance"].isna()] if "rule_tolerance" in curves.columns else curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, period in zip(axes, ("dev", "oos")):
        g = f[(f["period"] == period) & (f["framework"] == "historical")].sort_values("accepted_share")
        for i, t in enumerate(tolerances[:len(PALETTE)]):
            col = f"share_within_{t}"
            if col in g:
                ax.plot(g["accepted_share"], g[col], linewidth=2, color=PALETTE[i], label=f"|erreur| ≤ {t}")
        _axes(ax, f"{title} — {period}", "part des cas acceptés (par erreur prévue croissante)",
              "part des acceptés sous la tolérance")
        ax.set_ylim(0, 1.02)
    axes[0].legend(frameon=False, fontsize=8)
    w.fig(fig, "08_fiabilite", name)
