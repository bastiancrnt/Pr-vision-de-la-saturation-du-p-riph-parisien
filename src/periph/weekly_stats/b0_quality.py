"""Bloc 0 — Qualité des données et périmètre : observations réelles, valeurs reconstruites, semaines admissibles,
exclues, bords de période, effectifs par approche, sens et année."""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.weekly_stats.data import SERIES, SERIES_LABEL

STATUS_COLORS = {"observée complète": "#1f5fbf", "reconstruite (utilisée)": "#8fb4ec",
                 "exclue après reconstruction": "#e8731a", "non admissible / manquante": "#c9c9c9"}


def status_of(f: pd.DataFrame) -> np.ndarray:
    return np.select([f["used"] & ~f["reconstructed_used"], f["reconstructed_used"],
                      f["admissible"] & ~f["used"]],
                     list(STATUS_COLORS)[:3], default="non admissible / manquante")


def build(w, panel) -> None:
    cfg = panel.cfg
    f = panel.frame
    w.p(f"Exécution de référence : `{cfg.run_dir.name}` (lecture seule, jamais relancée). Années ISO étudiées : "
        f"{', '.join(map(str, cfg.years))} ; sous-période comparative : {', '.join(map(str, cfg.comparison_years))}. "
        f"Approches : {', '.join(cfg.scope.approaches)} (cercle = approche globale, tronçon = approche locale) ; "
        f"sens : {', '.join(cfg.scope.directions)}. Variable : niveau hebdomadaire moyen du taux d'occupation k (%). "
        f"Série principale : `{cfg.data.main_series}` ({SERIES_LABEL[cfg.data.main_series]}).")
    w.sec.kv({**{f"source : {k}": v for k, v in panel.sources.items()},
              "méthodes A de l'exécution": ", ".join(panel.a_methods), "référence A": panel.a_reference},
             "Sources lues (aucune n'est modifiée)")
    w.table(panel.removed, "Unités-semaines retirées à la lecture (garde-fou D11 : aucune semaine de 2026 ; semaines "
            "tronquées aux bords)", "lignes_retirees", formats={"first_week": "date", "last_week": "date"})
    w.safe("Semaines aux bords de la période", _boundaries, w, panel)
    w.safe("Effectifs par statut", _status_tables, w, panel)
    w.safe("Figure des statuts hebdomadaires", _status_figure, w, panel)
    w.safe("Recouvrement des séries", _series_overlap, w, panel)
    w.methods([
        "Semaine exploitable (`used`) : `train_ok` de la politique adaptative de l'exécution (D23-D25 : journée "
        "suffisante = 19 h observées, semaine admissible = 4 journées suffisantes, filtre d'erreur estimée 0,5 point). "
        "Aucun seuil n'est modifié par cette campagne.",
        "Valeur reconstruite : semaine exploitable dont au moins une cellule horaire ou une journée a été "
        "reconstruite (D24) ; la part reconstruite est la part des cellules ouvertes reconstruites.",
        f"Série `observed_strict` : moyenne des seules observations réelles si la couverture brute (cellules "
        f"observées / attendues) atteint {cfg.data.observed_min_coverage:.2f} (paramètre de la campagne, distinct "
        "des seuils de production).",
        "Une semaine manquante reste manquante : aucune valeur n'est remplacée par 0 ni interpolée par la campagne.",
        "Semaines ISO tronquées (semaine 1 de 2020 commençant le 30/12/2019, semaine 1 de 2026) : identifiées et "
        "exclues de toutes les analyses ; la semaine 1 de 2026 et toute semaine finissant après "
        f"{cfg.max_date} sont retirées dès la lecture."])


def _boundaries(w, panel) -> None:
    f = panel.frame
    b = f[f["boundary"]].groupby(["week_start", "iso_year", "iso_week"]).agg(
        n_unit_weeks=("unit_id", "size")).reset_index()
    if b.empty:
        w.p("Aucune semaine tronquée dans les tables lues.")
        return
    w.table(b, "Semaines ISO tronquées aux bords de la période (exclues)", "semaines_bords",
            formats={"week_start": "date"})


def _status_tables(w, panel) -> None:
    cfg = panel.cfg
    f = panel.frame[panel.frame["iso_year"].isin(cfg.years) & panel.frame["approach"].isin(cfg.scope.approaches)]
    f = f.assign(status=status_of(f))
    g = f.groupby(["approach", "direction", "iso_year"])
    t = g.agg(unit_weeks=("unit_id", "size"), units=("unit_id", "nunique"), bords=("boundary", "sum"),
              admissibles=("admissible", "sum"), exploitables=("used", "sum"),
              reconstruites=("reconstructed_used", "sum"),
              observed_strict=("observed_strict", lambda s: int(np.isfinite(s).sum())),
              observed_complete_only=("observed_complete_only", lambda s: int(np.isfinite(s).sum()))).reset_index()
    t["part_exploitable"] = t["exploitables"] / (t["unit_weeks"] - t["bords"]).clip(lower=1)
    t["part_reconstruite_parmi_exploitables"] = t["reconstruites"] / t["exploitables"].clip(lower=1)
    used = f[f["used"]]
    share = used.groupby(["approach", "direction", "iso_year"]).agg(
        part_cellules_reconstruites_moy=("reconstructed_cell_share", "mean"),
        part_cellules_reconstruites_p90=("reconstructed_cell_share", lambda s: s.quantile(0.9)),
        erreur_estimee_p50=("estimated_error", "median"),
        erreur_estimee_p90=("estimated_error", lambda s: s.quantile(0.9))).reset_index()
    t = t.merge(share, on=["approach", "direction", "iso_year"], how="left")
    w.heading("Effectifs et statuts des unités-semaines")
    w.table(t, "Unités-semaines par approche, sens et année ISO : admissibles, exploitables, reconstruites, séries "
            "d'observations réelles disponibles ; part de cellules reconstruites et erreur hebdomadaire estimée (D25, "
            "points de k) des semaines exploitables", "effectifs_statuts", max_rows=60, index_columns=3,
            formats={"part_exploitable": "pct", "part_reconstruite_parmi_exploitables": "pct",
                     "part_cellules_reconstruites_moy": "pct2", "part_cellules_reconstruites_p90": "pct2"})
    for (a, d), g2 in t.groupby(["approach", "direction"]):
        w.find(f"usable_share_{a}_{d}", dict(zip(g2["iso_year"].astype(str), g2["part_exploitable"])))
        w.find(f"reconstructed_share_{a}_{d}", dict(zip(g2["iso_year"].astype(str),
                                                         g2["part_reconstruite_parmi_exploitables"])))
    reasons = f[~f["used"] & ~f["boundary"]].groupby(["approach", "direction", "iso_year", "reason"]).size() \
        .rename("n").reset_index()
    w.csv(reasons, "motifs_exclusion", "motifs d'exclusion (politique de l'exécution) par approche, sens et année")
    per_unit = f[f["approach"] == "segment"].groupby(["unit_id", "direction", "iso_year"]).agg(
        semaines=("week_start", "size"), exploitables=("used", "sum"), reconstruites=("reconstructed_used", "sum"),
        couverture_brute_moy=("raw_coverage", "mean")).reset_index()
    w.csv(per_unit, "couverture_par_troncon_annee", "couverture et statuts par tronçon et année")
    pu = per_unit.groupby(["direction", "iso_year"])["exploitables"].describe()[["min", "25%", "50%", "75%", "max"]] \
        .reset_index()
    w.table(pu, "Distribution, entre tronçons, du nombre de semaines exploitables par année", index_columns=2)


def _status_figure(w, panel) -> None:
    cfg = panel.cfg
    f = panel.frame[(panel.frame["approach"] == "segment") & panel.frame["in_scope"]]
    if f.empty:
        w.unavailable("figure des statuts", "aucun tronçon dans le périmètre")
        return
    f = f.assign(status=status_of(f))
    dirs = panel.directions()
    fig, axes = S.figure(len(dirs), 1, height=2.3 * len(dirs) + 0.9, sharex=True)
    for ax, d in zip(axes[:, 0], dirs):
        g = f[f["direction"] == d]
        tab = g.groupby(["week_start", "status"]).size().unstack(fill_value=0).reindex(columns=list(STATUS_COLORS),
                                                                                        fill_value=0)
        share = tab.div(tab.sum(axis=1), axis=0)
        ax.stackplot(share.index, *[share[c].to_numpy() for c in STATUS_COLORS], colors=list(STATUS_COLORS.values()),
                     labels=list(STATUS_COLORS), edgecolor="white", linewidth=0.2)
        ax.set_ylim(0, 1)
        S.labels(ax, f"Sens {d} — {g['unit_id'].nunique()} tronçons sélectionnés", "semaine ISO (lundi)",
                 "part des tronçons")
    S.suptitle(fig, "Statut hebdomadaire des tronçons : observé, reconstruit, exclu",
               f"{min(cfg.years)}-{max(cfg.years)} ; politique adaptative de l'exécution ; bords exclus")
    S.legend_below(fig, axes, ncol=4)
    w.fig(fig, "statuts_hebdomadaires", "Part des tronçons de chaque sens selon le statut de la semaine : observée "
          "complète, reconstruite et utilisée, admissible mais exclue après reconstruction, non admissible ou "
          "manquante.", legend_rows=1)


def _series_overlap(w, panel) -> None:
    rows = []
    for a in panel.approaches():
        f = panel.data(a)
        for s in SERIES:
            v = np.isfinite(f[s])
            rows.append({"approach": a, "série": s, "unités-semaines disponibles": int(v.sum()),
                         "dont aussi dans la série principale": int((v & np.isfinite(f[panel.cfg.data.main_series])).sum())})
            if s != panel.cfg.data.main_series:
                both = v & np.isfinite(f[panel.cfg.data.main_series])
                diff = (f.loc[both, panel.cfg.data.main_series] - f.loc[both, s])
                rows[-1].update({"écart moyen (principale - série)": diff.mean(),
                                 "écart absolu moyen": diff.abs().mean(), "écart absolu p95": diff.abs().quantile(0.95)})
    t = pd.DataFrame(rows)
    w.heading("Séries comparées (sensibilité à la reconstruction)")
    w.table(t, "Disponibilité des séries et écarts aux semaines communes (points de k) ; les écarts non nuls "
            "proviennent des cellules reconstruites", "recouvrement_series", index_columns=2)
