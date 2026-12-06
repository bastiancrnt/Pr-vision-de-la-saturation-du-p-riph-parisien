"""03 — Reconstruction adaptative des semaines admissibles (D23-D26).

Distinctions maintenues : observations réelles / valeurs horaires reconstruites / moyennes journalières
reconstruites directement / moyennes hebdomadaires obtenues avec des valeurs reconstruites ; erreurs mesurées
par masquage (étude préalable) / indicateur d'erreur estimée (proxy non calibré, D25). L'ancienne reconstruction
horaire D12 n'est pas utilisée par cette politique : elle est présentée à part, en annexe.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.report.document import pct
from periph.run_analysis.plots import heatmap

METHOD_FR = {"interpolation": "interpolation du résidu au profil", "spatial": "voisinage spatial",
             "calendar_profile": "profil calendaire ajusté", "daily_direct": "journée reconstruite directement",
             "daily_direct_knn": "moyenne journalière directe : KNN", "failed": "échec",
             "daily_direct_calendar_coefficient": "moyenne journalière directe : coefficient calendaire",
             "daily_direct_failed": "moyenne journalière directe : échec"}
METHOD_COLORS = {"interpolation": "#1f5fbf", "spatial": "#13868f", "calendar_profile": "#e8731a",
                 "daily_direct": "#7b3fa0", "failed": "#c92a2a"}
# Correspondance méthodes de la politique adaptative -> variantes de l'étude préalable (D24).
STUDY_METHODS = {"interpolation": "M1_profil_interp", "spatial": "M2_d5_invdist",
                 "calendar_profile": "M3_profil_cal_adj_semaine", "daily_direct_knn": "M7_cal_adj_spatial",
                 "aucune reconstruction (référence)": "M0_aucune"}
GAP_ORDER = ["1h", "2-6h", "7-24h", "25-72h", ">72h", "full_or_mostly_missing_day"]


def build(w) -> None:
    an, art = w.an, w.an.art
    w.p("La politique adaptative reconstruit les cellules manquantes des seules semaines admissibles (au moins "
        f"{art.weekly.adaptive_coverage.min_sufficient_days_per_week} journées d'au moins "
        f"{art.weekly.adaptive_coverage.min_observed_hours_per_day:g} heures réellement observées). Une journée "
        f"observée à moins de {pct(art.weekly.adaptive_reconstruction.daily_direct.max_observed_share, 0)} reçoit une "
        "**moyenne journalière reconstruite directement** (jamais assimilée à des observations horaires) ; les autres "
        "heures manquantes reçoivent une **valeur horaire reconstruite**. Les valeurs reconstruites servent aux cibles "
        "hebdomadaires d'apprentissage (A, C) ; elles ne servent jamais de vérité terrain pour l'évaluation.")
    _summary(w)
    _methods(w)
    _shares(w)
    _examples(w)
    _errors(w)
    _impact(w)


def _summary(w) -> None:
    art, an = w.an.art, w.an
    s = art.json("weekly/coverage/reconstruction_summary.json")
    w.heading("Volumes reconstruits")
    if not s:
        w.unavailable("synthèse de la reconstruction", "weekly/coverage/reconstruction_summary.json absent")
        return
    to = s.get("cells_to_reconstruct", 0) or 0
    rows = [("cellules à reconstruire (semaines admissibles)", s.get("cells_to_reconstruct"), 1.0 if to else np.nan),
            ("valeurs horaires reconstruites", s.get("cells_reconstructed_hourly"),
             s.get("cells_reconstructed_hourly", 0) / to if to else np.nan),
            ("cellules couvertes par une moyenne journalière directe", s.get("cells_in_daily_direct_days"),
             s.get("cells_in_daily_direct_days", 0) / to if to else np.nan),
            ("échecs (cellules)", s.get("cells_failed"), s.get("cells_failed", 0) / to if to else np.nan),
            ("journées-tronçons reconstruites directement", s.get("daily_direct_days"), np.nan),
            ("semaines-tronçons admissibles", s.get("segment_weeks_admissible"), np.nan),
            ("semaines-cercles admissibles", s.get("ring_weeks_admissible"), np.nan),
            ("fin (exclue) de l'ajustement des paramètres", s.get("params_fit_end_local"), np.nan),
            ("durée totale (s)", s.get("total_seconds"), np.nan)]
    w.table(pd.DataFrame(rows, columns=["indicateur", "valeur", "part des cellules à reconstruire"]),
            "Synthèse de la reconstruction adaptative", "synthese_reconstruction",
            formats={"part des cellules à reconstruire": "pct2"}, sources=["weekly/coverage/reconstruction_summary.json"])
    an.findings["recon_cells"] = to
    an.findings["recon_failed"] = s.get("cells_failed", 0)


def _methods(w) -> None:
    art = w.an.art
    mu = art.csv("weekly/coverage/reconstruction_method_usage.csv")
    w.heading("Méthodes utilisées selon la durée des interruptions")
    if mu is None:
        w.unavailable("usage des méthodes", "weekly/coverage/reconstruction_method_usage.csv absent")
        return
    w.table(mu.assign(méthode=mu["method"].map(METHOD_FR).fillna(mu["method"])),
            "Méthodes de reconstruction par classe de durée d'interruption (cellules horaires ou journées-tronçons)",
            source="weekly/coverage/reconstruction_method_usage.csv")
    h = mu[mu["unit"] == "hourly_cells"]
    piv = h.pivot_table(index="gap_class", columns="method", values="n_cells", aggfunc="sum", fill_value=0)
    piv = piv.reindex([g for g in GAP_ORDER if g in piv.index] + [g for g in piv.index if g not in GAP_ORDER])
    share = piv.div(piv.sum(axis=1), axis=0)
    fig, axes = S.figure(1, 2, height=3.3)
    ax = axes[0, 0]
    left = np.zeros(len(share))
    for m in share.columns:
        ax.barh(share.index.astype(str), 100 * share[m], left=left, color=METHOD_COLORS.get(m, "#999999"),
                label=METHOD_FR.get(m, m))
        left += 100 * share[m].to_numpy()
    ax.invert_yaxis()
    S.labels(ax, "Part des cellules par méthode", "cellules de la classe (%)", "durée de l'interruption")
    ax = axes[0, 1]
    ax.barh(piv.index.astype(str), piv.sum(axis=1), color="#555555")
    ax.invert_yaxis()
    ax.set_xscale("log")
    S.labels(ax, "Cellules à reconstruire", "cellules (échelle log)", "")
    S.suptitle(fig, "Méthodes de reconstruction horaire selon la durée de l'interruption",
               "semaines admissibles, toutes années de développement ; « journée reconstruite directement » : "
               "cellules couvertes par une moyenne journalière")
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "methodes_par_duree", "Répartition des cellules à reconstruire par méthode et par classe de durée "
          "d'interruption.", legend_rows=2)
    dd = mu[mu["unit"] == "segment_days"]
    if len(dd):
        tot = dd["n_cells"].sum()
        w.p("Journées reconstruites directement : " + ", ".join(
            f"{METHOD_FR.get(r.method, r.method)} {int(r.n_cells)} ({pct(r.n_cells / tot if tot else np.nan)})"
            for r in dd.itertuples()) + ".")


def _shares(w) -> None:
    art, an = w.an.art, w.an
    sw = art.p_parquet("weekly_reconstruction/segment_weeks.parquet", columns=[
        "unit_id", "direction", "iso_year", "week_start", "n_hours_expected", "n_observed_hours", "n_closed_hours",
        "admissible", "truncated", "n_cells_interpolation", "n_cells_spatial", "n_cells_calendar_profile",
        "n_cells_failed", "n_hours_daily_direct", "n_days_knn", "n_days_calendar_coefficient", "max_gap_hours",
        "k_mean_observed", "k_mean_adaptive"])
    w.heading("Proportion reconstruite par année, mois, cercle et tronçon")
    if sw is None:
        w.unavailable("proportions reconstruites", "weekly_reconstruction/segment_weeks.parquet absent")
        return
    a = sw[sw["admissible"] & ~sw["truncated"]].copy()
    a["hourly"] = a[["n_cells_interpolation", "n_cells_spatial", "n_cells_calendar_profile"]].sum(axis=1)
    a["open_h"] = a["n_hours_expected"] - a["n_closed_hours"]
    a["share_obs"] = a["n_observed_hours"] / a["open_h"]
    a["share_hourly"] = a["hourly"] / a["open_h"]
    a["share_daily"] = a["n_hours_daily_direct"] / a["open_h"]
    a["month"] = pd.to_datetime(a["week_start"]).dt.to_period("M")
    yr = a.groupby(["iso_year", "direction"]).agg(semaines=("unit_id", "size"), observé=("share_obs", "mean"),
                                                  horaire_reconstruit=("share_hourly", "mean"),
                                                  journalier_direct=("share_daily", "mean"),
                                                  semaines_avec_reconstruction=("share_hourly", lambda s: 0)).reset_index()
    yr["semaines_avec_reconstruction"] = a.assign(r=(a["hourly"] + a["n_hours_daily_direct"]) > 0).groupby(
        ["iso_year", "direction"])["r"].mean().to_numpy()
    w.table(yr, "Semaines-tronçons admissibles : parts moyennes des heures ouvertes observées, reconstruites à la "
            "maille horaire et couvertes par une moyenne journalière directe", "parts_par_annee",
            formats={"observé": "pct", "horaire_reconstruit": "pct2", "journalier_direct": "pct2",
                     "semaines_avec_reconstruction": "pct", "semaines": "int"}, index_columns=2)
    m = a.groupby(["month", "direction"])[["share_hourly", "share_daily"]].mean().reset_index()
    fig, axes = S.figure(1, 1, height=3.1)
    ax = axes[0, 0]
    for d, g in m.groupby("direction"):
        x = g["month"].dt.to_timestamp()
        ax.plot(x, 100 * (g["share_hourly"] + g["share_daily"]), color=S.DIRECTION.get(d), label=f"sens {d} : total")
        ax.plot(x, 100 * g["share_daily"], color=S.DIRECTION.get(d), ls=":", label=f"sens {d} : journalier direct")
    for y in an.art.weekly.validation_years:
        ax.axvspan(pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31"), color="#f1f3f5", zorder=0)
    S.labels(ax, "", "mois", "heures ouvertes reconstruites (%)")
    S.suptitle(fig, "Part reconstruite des semaines admissibles, par mois",
               "moyenne des semaines-tronçons admissibles ; fond grisé : années de validation")
    S.legend_below(fig, axes, ncol=4)
    w.fig(fig, "part_reconstruite_mensuelle", "Part des heures ouvertes reconstruites (horaire + journalier direct) "
          "dans les semaines admissibles, par mois et par sens.", legend_rows=1)
    w.csv(m.astype({"month": str}), "parts_par_mois")
    w.attach("parts_par_mois.csv")
    pol = art.parquet("weekly/coverage/unit_weeks_policy.parquet", columns=[
        "approach", "unit_id", "direction", "iso_year", "week_start", "train_ok", "reconstructed",
        "reconstructed_cell_share", "n_daily_direct_days", "estimated_error"])
    if pol is not None:
        used = pol[pol["train_ok"]]
        fig, axes = S.figure(1, 2, height=3.1)
        for ax, (ap, g) in zip(axes[0], used.groupby("approach")):
            v = 100 * g["reconstructed_cell_share"].fillna(0)
            ax.hist(v, bins=np.linspace(0, max(1, v.max()), 40), color=S.STRATEGY["A"])
            ax.set_yscale("log")
            S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)} (n = {len(g)})", "cellules reconstruites (%)",
                     "unités-semaines (log)")
        S.suptitle(fig, "Distribution de la proportion reconstruite par unité-semaine utilisée",
                   "unités-semaines retenues pour l'apprentissage, toutes années")
        w.fig(fig, "distribution_part_reconstruite", "Distribution de la part des cellules reconstruites dans les "
              "unités-semaines utilisées pour l'apprentissage.")
        q = used.groupby("approach")["reconstructed_cell_share"].describe(percentiles=[0.5, 0.9, 0.99]).reset_index()
        w.table(q, "Proportion de cellules reconstruites par unité-semaine utilisée (statistiques)",
                "part_reconstruite_stats", sources=["weekly/coverage/unit_weeks_policy.parquet"])
        top = used[used["approach"] == "segment"].sort_values("reconstructed_cell_share", ascending=False).head(20)
        w.table(top[["unit_id", "direction", "iso_year", "week_start", "reconstructed_cell_share",
                     "n_daily_direct_days", "estimated_error"]],
                "Les 20 semaines-tronçons les plus fortement reconstruites (utilisées pour l'apprentissage)",
                "semaines_plus_reconstruites", formats={"reconstructed_cell_share": "pct", "week_start": "date"})
    seg = art.p_parquet("topology/segments.parquet", columns=["iu_ac", "position"])
    by_seg = a.groupby(["direction", "unit_id"])[["share_hourly", "share_daily"]].mean().reset_index()
    if seg is not None:
        by_seg = by_seg.merge(seg.assign(unit_id=seg["iu_ac"].astype(str))[["unit_id", "position"]], on="unit_id")
        fig, axes = S.figure(2, 1, height=4.6)
        for ax, (d, g) in zip(axes[:, 0], by_seg.sort_values("position").groupby("direction")):
            ax.bar(g["position"], 100 * g["share_hourly"], color=S.DIRECTION.get(d), label="horaire")
            ax.bar(g["position"], 100 * g["share_daily"], bottom=100 * g["share_hourly"], color="#bbbbbb",
                   label="journalier direct")
            S.labels(ax, f"Sens {d}", "position sur l'anneau", "heures reconstruites (%)")
        S.suptitle(fig, "Part reconstruite moyenne par tronçon", "semaines admissibles, toutes années")
        S.legend_below(fig, axes)
        w.fig(fig, "part_reconstruite_troncon", "Part moyenne des heures ouvertes reconstruites par tronçon (ordre "
              "topologique).", legend_rows=1)
        w.csv(by_seg, "parts_par_troncon")
        w.attach("parts_par_troncon.csv")


def _examples(w) -> None:
    an, art = w.an, w.an.art
    w.heading("Exemples de séries avant et après reconstruction")
    cells = art.p_parquet("weekly_reconstruction/cells.parquet")
    sd = art.p_parquet("weekly_reconstruction/segment_days.parquet",
                       columns=["date", "unit_id", "day_status", "k_mean_adaptive"])
    if cells is None or an.shapes is None:
        w.unavailable("exemples avant / après reconstruction",
                      "cellules observées ou valeurs reconstruites indisponibles (facteurs de forme non chargés)")
        return
    tz = art.settings.time.source_timezone
    cells["local"] = pd.to_datetime(cells["ts_utc"], utc=True).dt.tz_convert(tz).dt.tz_localize(None)
    cells["week"] = cells["local"].dt.normalize() - pd.to_timedelta(cells["local"].dt.day_of_week, unit="D")
    w.p("Critère de sélection (déterministe) : pour chaque méthode horaire, la semaine-tronçon comptant le plus de "
        "cellules reconstruites par cette méthode (à égalité, la plus ancienne) ; pour la moyenne journalière directe, "
        "la première journée reconstruite par KNN. Courbe noire : observations réelles ; points colorés : valeurs "
        "horaires reconstruites ; segment horizontal : moyenne journalière reconstruite directement.")
    examples = []
    for m in ["interpolation", "spatial", "calendar_profile"]:
        g = cells[cells["method"].astype(str) == m]
        if len(g):
            c = g.groupby(["iu_ac", "week"]).size().reset_index(name="n").sort_values(["n", "week"],
                                                                                    ascending=[False, True]).iloc[0]
            examples.append((m, int(c["iu_ac"]), pd.Timestamp(c["week"])))
    if sd is not None:
        dk = sd[sd["day_status"] == "daily_direct_knn"].sort_values("date")
        if len(dk):
            r = dk.iloc[0]
            dd = pd.Timestamp(r["date"])
            examples.append(("daily_direct", int(r["unit_id"]), dd - pd.Timedelta(days=dd.day_of_week)))
    if not examples:
        w.unavailable("exemples avant / après reconstruction", "aucune cellule reconstruite")
        return
    cd = an.shapes.cells
    times = pd.DatetimeIndex(cd.grid.times_local).tz_localize(None) if getattr(cd.grid.times_local, "tz", None) \
        else pd.DatetimeIndex(cd.grid.times_local)
    col = {int(s): j for j, s in enumerate(cd.segments)}
    fig, axes = S.figure(len(examples), 1, height=2.0 * len(examples) + 0.6)
    for ax, (m, seg, week) in zip(axes[:, 0], examples):
        sel = (times >= week) & (times < week + pd.Timedelta(days=7))
        j = col.get(seg)
        if j is None:
            continue
        ax.plot(times[sel], cd.k_obs[sel, j], color=S.STRATEGY["observed"], lw=1, label="observé")
        g = cells[(cells["iu_ac"] == seg) & (cells["week"] == week)]
        for mm, gm in g.groupby(g["method"].astype(str)):
            ax.scatter(gm["local"], gm["k_reconstructed"], s=6, color=METHOD_COLORS.get(mm, "#999999"),
                       label=METHOD_FR.get(mm, mm), zorder=3)
        if sd is not None:
            dd = sd[(sd["unit_id"].astype(str) == str(seg)) & sd["day_status"].str.startswith("daily_direct")
                    & (pd.to_datetime(sd["date"]) >= week) & (pd.to_datetime(sd["date"]) < week + pd.Timedelta(days=7))]
            for r in dd.itertuples():
                d0 = pd.Timestamp(r.date)
                ax.hlines(r.k_mean_adaptive, d0, d0 + pd.Timedelta(days=1), color=METHOD_COLORS["daily_direct"], lw=2.2,
                          label=METHOD_FR["daily_direct"])
        S.labels(ax, f"Tronçon {seg}, semaine du {week:%Y-%m-%d} — exemple « {METHOD_FR.get(m, m)} »", "",
                 "k (%)")
    S.suptitle(fig, "Séries horaires avant et après reconstruction (exemples)", "heure locale ; une semaine par exemple")
    S.legend_below(fig, axes, ncol=4)
    w.fig(fig, "exemples_reconstruction", "Exemples de semaines reconstruites : observations réelles et valeurs "
          "reconstruites selon la méthode.", legend_rows=1)


def _errors(w) -> None:
    an, art = w.an, w.an.art
    w.heading("Erreurs de reconstruction : mesures par masquage et indicateur estimé")
    from periph.config import PROJECT_ROOT
    study = PROJECT_ROOT / "reports" / "analyse_reconstruction_hebdomadaire"
    g = study / "05_erreurs_hebdomadaires" / "metriques_hebdo_global.csv"
    if g.is_file():
        m = pd.read_csv(g, encoding="utf-8-sig")
        keep = m[m["method"].isin(STUDY_METHODS.values())]
        cols = [c for c in ["level", "framework", "period", "method", "n", "mae", "rmse", "bias", "p90_ae",
                            "failure_rate", "mae_gain_vs_m0"] if c in keep]
        inv = {v: k for k, v in STUDY_METHODS.items()}
        tab = keep[cols].assign(méthode_politique=keep["method"].map(inv))
        w.p("Les erreurs **réellement mesurées** proviennent de l'étude préalable par masquage "
            f"(`{study.name}`, cadre temps réel et historique, mode rapide). Elles n'ont pas été recalculées pour "
            "cette exécution ; les méthodes de la politique adaptative correspondent par construction aux variantes "
            "de l'étude (D24), mais la fenêtre KNN de 12 semaines n'a pas été testée pour M7 (signalé en D24).")
        w.table(tab, "Erreur hebdomadaire mesurée par masquage (étude préalable), méthodes retenues par la politique",
                sources=[g.relative_to(PROJECT_ROOT).as_posix()],
                synthesis=f"{len(tab)} lignes sur {len(m)} : méthodes retenues par la politique et référence M0",
                index_columns=4)
    else:
        w.unavailable("erreurs de reconstruction mesurées par masquage",
                      f"étude préalable introuvable ({study}) ; aucune expérience de masquage n'est exécutée par "
                      "la simulation")
    rel = art.weekly.reliability
    w.kv({**{f"σ horaire : {k}": v for k, v in rel.cell_rmse.items()},
          **{f"σ journalier : {k}": v for k, v in rel.day_rmse.items()},
          "quantile de l'erreur estimée": rel.quantile, "filtre d'erreur actif": rel.error_filter.enabled,
          "tolérance du filtre (points)": rel.error_filter.tolerance, "pondération active": rel.weighting.enabled},
         "Paramètres de l'indicateur d'erreur estimée (D25 : proxy non calibré)", key="Paramètre")
    pol = art.parquet("weekly/coverage/unit_weeks_policy.parquet",
                      columns=["approach", "train_ok", "reconstructed", "estimated_error", "weight"])
    if pol is not None:
        r = pol[pol["reconstructed"] & pol["estimated_error"].notna()]
        if len(r):
            fig, axes = S.figure(1, 2, height=3.1)
            for ax, (ap, g) in zip(axes[0], r.groupby("approach")):
                ax.hist(g["estimated_error"], bins=40, color="#888888")
                ax.axvline(rel.error_filter.tolerance, color="#c92a2a", ls=":", lw=1)
                ax.set_yscale("log")
                S.labels(ax, f"Approche {S.APPROACH_LABEL.get(ap, ap)} (n = {len(g)})",
                         f"erreur hebdomadaire estimée (points de k, quantile {rel.quantile:g})", "unités-semaines (log)")
            S.suptitle(fig, "Indicateur d'erreur estimée des semaines reconstruites (non calibré)",
                       "trait rouge : tolérance du filtre D25" + ("" if rel.error_filter.enabled else
                                                                    " (filtre désactivé dans cette exécution)"))
            w.fig(fig, "erreur_estimee", "Distribution de l'indicateur d'erreur hebdomadaire estimée : proxy non "
                  "calibré, à ne pas confondre avec une erreur mesurée.")
            above = (r["estimated_error"] > rel.error_filter.tolerance).groupby(r["approach"]).mean()
            w.p("Part des unités-semaines reconstruites dont l'erreur estimée dépasse la tolérance de "
                f"{rel.error_filter.tolerance:g} point : " + ", ".join(
                    f"{S.APPROACH_LABEL.get(k, k)} {pct(v)}" for k, v in above.items()) +
                (". Le filtre étant désactivé, ces semaines sont utilisées." if not rel.error_filter.enabled else "."))
    wd = art.csv("weekly/coverage/training_weights_distribution.csv")
    if wd is not None:
        w.table(wd, "Distribution des poids d'apprentissage des unités-semaines retenues",
                source="weekly/coverage/training_weights_distribution.csv", formats={"share_weight_lt_1": "pct"})


def _impact(w) -> None:
    art = w.an.art
    w.heading("Effet de la reconstruction sur les cibles et sur la quantité de données exploitables")
    sw = art.p_parquet("weekly_reconstruction/segment_weeks.parquet", columns=[
        "direction", "iso_year", "admissible", "truncated", "k_mean_observed", "k_mean_adaptive", "k_mean_weekly_direct"])
    if sw is not None:
        a = sw[sw["admissible"] & ~sw["truncated"]]
        d = (a["k_mean_adaptive"] - a["k_mean_observed"]).dropna()
        d2 = (a["k_mean_weekly_direct"] - a["k_mean_adaptive"]).dropna()
        fig, axes = S.figure(1, 2, height=3.0)
        axes[0, 0].hist(d.clip(-5, 5), bins=60, color=S.STRATEGY["B"])
        axes[0, 0].set_yscale("log")
        S.labels(axes[0, 0], "Moyenne avec reconstruction − moyenne observée", "écart (points de k, borné à ±5)",
                 "semaines-tronçons (log)")
        if len(d2):
            axes[0, 1].hist(d2.clip(-5, 5), bins=60, color="#888888")
            axes[0, 1].set_yscale("log")
        S.labels(axes[0, 1], "Estimateur hebdomadaire direct − moyenne adaptative", "écart (points de k)",
                 "semaines-tronçons (log)")
        S.suptitle(fig, "Effet de la reconstruction sur le niveau hebdomadaire", "semaines-tronçons admissibles ; "
                   "estimateur direct publié, non utilisé par défaut (D24)")
        w.fig(fig, "effet_niveau_hebdomadaire", "Écart entre la moyenne hebdomadaire calculée avec les valeurs "
              "reconstruites et la moyenne des seules observations (gauche) ; écart de l'estimateur direct (droite).")
        st = pd.DataFrame([{"comparaison": "adaptative − observée", "n": len(d), "moyenne": d.mean(),
                            "écart absolu moyen": d.abs().mean(), "P95 |écart|": d.abs().quantile(0.95)},
                           {"comparaison": "directe − adaptative", "n": len(d2), "moyenne": d2.mean() if len(d2) else np.nan,
                            "écart absolu moyen": d2.abs().mean() if len(d2) else np.nan,
                            "P95 |écart|": d2.abs().quantile(0.95) if len(d2) else np.nan}])
        w.table(st, "Écarts entre estimateurs du niveau hebdomadaire (points de k)", "ecarts_estimateurs")
    st = art.csv("weekly/coverage/week_status_by_year.csv")
    if st is not None:
        t = st.groupby("approach")[["n_unit_weeks", "admissible_before_reconstruction", "used_for_training",
                                    "used_reconstructed", "legacy_usable"]].sum().reset_index()
        t["gain vs D19"] = t["used_for_training"] - t["legacy_usable"]
        t["gain relatif"] = t["gain vs D19"] / t["legacy_usable"]
        w.table(t, "Quantité de données exploitables : politique adaptative et règle D19 (toutes années)",
                "gain_donnees_exploitables", formats={"gain relatif": "pct"},
                sources=["weekly/coverage/week_status_by_year.csv"])
