"""01 — Qualité des données : effectifs, exclusions, états, couvertures, interruptions, semaines admissibles."""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.report.document import pct
from periph.run_analysis.plots import heatmap

STATE_FR = {"valid": "valide", "closed": "fermeture (barré)", "invalid": "invalide", "k_missing": "k manquant",
            "out_of_range": "hors bornes"}
GAP_FR = {"short": "courte (≤ 3 h)", "medium": "moyenne (4–72 h)", "long": "longue (> 72 h)", "closure": "fermeture"}


def build(w) -> None:
    an, art = w.an, w.an.art
    if art.processed is None:
        w.unavailable("diagnostics de qualité", "dossier `processed_dir` de l'exécution introuvable")
        return
    w.p("Cette section décrit les observations disponibles avant toute modélisation : effectifs lus et exclus, "
        "doublons, états des observations, couvertures temporelles et spatiales, interruptions, puis le statut des "
        "unités-semaines selon la politique de couverture de l'exécution. Les proportions sont rapportées à "
        "l'effectif de référence indiqué dans chaque tableau.")
    _counts(w)
    _states(w)
    _coverage(w)
    _days_weeks(w)
    _gaps(w)
    _week_status(w)


# --------------------------------------------------------------------------- effectifs
def _counts(w) -> None:
    art = w.an.art
    c = art.p_json("quality/ingest_counts.json")
    w.heading("Effectifs initiaux, exclusions et doublons")
    if not c:
        w.unavailable("effectifs d'ingestion", "quality/ingest_counts.json absent")
        return
    read = c.get("rows_read", np.nan)
    rows = [(k, v, v / read if isinstance(v, (int, float)) and read else np.nan) for k, v in c.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)]
    df = pd.DataFrame(rows, columns=["indicateur", "effectif", "part des lignes lues"])
    w.table(df, "Effectifs d'ingestion et de nettoyage (part rapportée aux lignes lues)", "effectifs_ingestion",
            formats={"part des lignes lues": "pct2"})
    w.an.findings["obs_retained"] = c.get("observations_retained")
    w.an.findings["rows_read"] = read
    w.p(f"Sur {read:,} lignes lues, {c.get('observations_retained', 0):,} observations sont retenues "
        f"({pct(c.get('observations_retained', 0) / read if read else np.nan)}). Les doublons identiques "
        f"({c.get('duplicate_identical_keys', 0):,} clés) sont réduits à une copie ; les doublons contradictoires "
        f"({c.get('duplicate_contradictory_keys', 0):,} clés) sont exclus. Les horodates locales inexistantes "
        f"(passage à l'heure d'été : {c.get('excluded_dst_nonexistent_local_time', 0):,} lignes) et ambiguës "
        f"(passage à l'heure d'hiver : {c.get('excluded_dst_ambiguous_local_time', 0):,} lignes) sont écartées "
        f"(politique `{art.settings.time.dst_ambiguous_policy}`).".replace(",", " "))
    ex = art.p_csv("quality/exclusions_by_reason.csv")
    if ex is not None:
        ex = ex.assign(part=ex["n_rows"] / read if read else np.nan)
        w.table(ex, "Motifs d'exclusion des lignes sources", "exclusions_par_motif", formats={"part": "pct2"},
                sources=["data/processed/quality/exclusions_by_reason.csv"])
    exc = art.p_parquet("quality/exclusions.parquet", columns=["reason", "ts_utc"])
    if exc is not None and len(exc):
        tz = art.settings.time.source_timezone
        yr = pd.to_datetime(exc["ts_utc"], utc=True).dt.tz_convert(tz).dt.year
        t = exc.assign(année=yr).groupby(["reason", "année"]).size().unstack(fill_value=0)
        w.table(t.reset_index(), "Exclusions par motif et par année (traitement des changements d'heure et "
                "des doublons)", "exclusions_par_annee")


# --------------------------------------------------------------------------- états des observations
def _states(w) -> None:
    art = w.an.art
    st = art.p_csv("quality/observation_states.csv")
    w.heading("États des observations par année et par sens")
    if st is None:
        w.unavailable("états des observations", "quality/observation_states.csv absent")
        return
    tot = st.groupby(["year_local", "direction"])["n_rows"].transform("sum")
    st = st.assign(part=st["n_rows"] / tot)
    piv = st.pivot_table(index=["year_local", "direction"], columns="state", values="part", fill_value=0)
    w.table(piv.reset_index().rename(columns=STATE_FR), "Répartition des lignes par état (part des lignes de "
            "l'année et du sens)", "etats_par_annee_sens", formats={v: "pct" for v in STATE_FR.values()},
            sources=["data/processed/quality/observation_states.csv"], index_columns=2)
    fig, axes = S.figure(1, 2, height=3.3)
    states = [s for s in STATE_FR if s in piv.columns]
    colors = ["#2b8a3e", "#c92a2a", "#e67700", "#5f3dc4", "#868e96"]
    for ax, d in zip(axes[0], ["PI", "PE"]):
        sub = piv.xs(d, level="direction") if d in piv.index.get_level_values("direction") else None
        if sub is None:
            continue
        bottom = np.zeros(len(sub))
        for s, c in zip(states, colors):
            if s == "valid":
                continue
            ax.bar(sub.index.astype(str), 100 * sub[s], bottom=bottom, color=c, label=STATE_FR[s])
            bottom += 100 * sub[s].to_numpy()
        S.labels(ax, f"Sens {d}", "année", "lignes non valides (% des lignes)")
    S.suptitle(fig, "États non valides des observations par année", "part des lignes sources de l'année ; "
               "complément = observations valides")
    S.legend_below(fig, axes)
    w.fig(fig, "etats_non_valides", "Part des observations non valides par état, par année et par sens.",
          legend_rows=1)


# --------------------------------------------------------------------------- couvertures
def _coverage(w) -> None:
    art = w.an.art
    cov = art.p_csv("quality/coverage_by_segment_year.csv")
    seg = art.p_parquet("topology/segments.parquet", columns=["iu_ac", "direction", "position"])
    sel = art.p_parquet("segments_selection.parquet", columns=["iu_ac", "selected"])
    w.heading("Couverture temporelle et spatiale")
    if cov is not None and seg is not None:
        cov = cov.merge(seg, on="iu_ac", how="left").merge(sel, on="iu_ac", how="left")
        yearly = cov.groupby(["year_local", "direction"]).apply(
            lambda g: pd.Series({"tronçons": g["iu_ac"].nunique(), "couverture valide moyenne": g["valid_coverage"].mean(),
                                 "couverture (tronçons sélectionnés)": g.loc[g["selected"] == True, "valid_coverage"].mean(),  # noqa: E712
                                 "tronçons ≥ 0,80": (g["valid_coverage"] >= 0.8).mean()}),
            include_groups=False).reset_index()
        w.table(yearly, "Couverture valide (heures valides / heures de l'année) par année et par sens",
                "couverture_par_annee", formats={c: "pct" for c in yearly.columns[3:]} | {"tronçons": "int"},
                sources=["data/processed/quality/coverage_by_segment_year.csv"], index_columns=2)
        fig, axes = S.figure(1, 2, height=6.2, sharey=False)
        for ax, d in zip(axes[0], ["PI", "PE"]):
            g = cov[cov["direction"] == d]
            piv = g.pivot_table(index="position", columns="year_local", values="valid_coverage")
            heatmap(ax, 100 * piv.to_numpy(), piv.columns, piv.index, "couverture valide (%)", vmin=0, vmax=100,
                    ystep=max(1, len(piv) // 20))
            S.labels(ax, f"Sens {d}", "année", "position du tronçon sur l'anneau")
        S.suptitle(fig, "Couverture valide par tronçon et par année", "tous les tronçons PI / PE (sélectionnés ou "
                   "non) ; couverture = heures valides / heures de l'année")
        w.fig(fig, "couverture_troncon_annee", "Couverture valide de chaque tronçon (ordre topologique) et de chaque "
              "année.")
    ud = art.p_parquet("weekly/units_daily.parquet", columns=["date", "approach", "direction", "cell_coverage",
                                                              "spatial_coverage"])
    if ud is not None and len(ud):
        ud = ud[ud["approach"] == "segment"].assign(mois=lambda f: pd.to_datetime(f["date"]).dt.to_period("M"))
        m = ud.groupby(["mois", "direction"])["cell_coverage"].mean().unstack()
        fig, axes = S.figure(1, 1, height=3.0)
        ax = axes[0, 0]
        for d in m.columns:
            ax.plot(m.index.to_timestamp(), 100 * m[d], color=S.DIRECTION.get(d), label=f"sens {d}")
        S.labels(ax, "", "mois", "cellules observées (%)")
        ax.set_ylim(0, 105)
        S.suptitle(fig, "Couverture mensuelle des tronçons sélectionnés",
                   "moyenne des parts de cellules (tronçon × heure) observées ; tronçons sélectionnés")
        S.legend_below(fig, axes)
        w.fig(fig, "couverture_mensuelle", "Couverture mensuelle par sens (tronçons sélectionnés).", legend_rows=1)
        tab = m.reset_index().assign(mois=lambda f: f["mois"].astype(str))
        w.table(tab, "Couverture mensuelle par sens (part des cellules observées)", "couverture_mensuelle",
                formats={"PI": "pct", "PE": "pct"})


# --------------------------------------------------------------------------- journées et semaines
def _days_weeks(w) -> None:
    art = w.an.art
    ad = art.weekly.adaptive_coverage
    sd = art.p_parquet("weekly_reconstruction/segment_days.parquet",
                       columns=["date", "direction", "n_hours", "n_observed_hours", "sufficient"])
    w.heading("Heures observées par journée et journées suffisantes par semaine")
    if sd is None:
        w.unavailable("distribution des heures observées par journée", "weekly_reconstruction/segment_days.parquet absent")
        return
    sd = sd.assign(année=pd.to_datetime(sd["date"]).dt.year)
    fig, axes = S.figure(1, 2, height=3.2)
    bins = np.arange(-0.5, 25.5 + 1, 1)
    for ax, d in zip(axes[0], ["PI", "PE"]):
        g = sd[sd["direction"] == d]
        for y, gy in g.groupby("année"):
            h, _ = np.histogram(gy["n_observed_hours"], bins=bins)
            ax.plot(bins[:-1] + 0.5, 100 * h / max(len(gy), 1), marker=".", lw=1, label=str(y))
        ax.axvline(ad.min_observed_hours_per_day - 0.5, color="#c92a2a", ls=":", lw=1)
        ax.set_yscale("log")
        S.labels(ax, f"Sens {d}", "heures réellement observées dans la journée", "journées-tronçons (%, échelle log)")
    S.suptitle(fig, "Distribution du nombre d'heures observées par journée",
               f"tronçons sélectionnés ; trait rouge : seuil de journée suffisante ({ad.min_observed_hours_per_day:g} h)")
    S.legend_below(fig, axes, ncol=7)
    w.fig(fig, "heures_observees_par_jour", "Distribution des heures réellement observées par journée-tronçon, par "
          "année et par sens.", legend_rows=1)
    tab = sd.groupby(["année", "direction"]).agg(journées=("sufficient", "size"), suffisantes=("sufficient", "mean"),
                                                 complètes=("n_observed_hours", lambda s: 0),
                                                 vides=("n_observed_hours", lambda s: (s == 0).mean())).reset_index()
    full = sd.assign(c=sd["n_observed_hours"] >= sd["n_hours"]).groupby(["année", "direction"])["c"].mean().to_numpy()
    tab["complètes"] = full
    w.table(tab, "Journées-tronçons suffisamment renseignées, complètes et vides (parts)", "journees_par_annee",
            formats={"suffisantes": "pct", "complètes": "pct", "vides": "pct", "journées": "int"}, index_columns=2)
    sw = art.p_parquet("weekly_reconstruction/segment_weeks.parquet",
                       columns=["direction", "iso_year", "n_sufficient_days", "admissible", "truncated"])
    if sw is not None:
        sw = sw[~sw["truncated"]]
        cnt = sw.groupby(["direction", "n_sufficient_days"]).size().unstack(0, fill_value=0)
        share = cnt / cnt.sum()
        fig, axes = S.figure(1, 1, height=3.0)
        ax = axes[0, 0]
        x = share.index.to_numpy()
        for i, d in enumerate(share.columns):
            ax.bar(x + (i - 0.5) * 0.4, 100 * share[d], 0.38, color=S.DIRECTION.get(d), label=f"sens {d}")
        ax.axvline(ad.min_sufficient_days_per_week - 0.5, color="#c92a2a", ls=":", lw=1)
        S.labels(ax, "", "journées suffisamment renseignées dans la semaine", "semaines-tronçons (%)")
        S.suptitle(fig, "Journées suffisantes par semaine-tronçon",
                   f"toutes années, semaines complètes ; trait rouge : seuil d'admissibilité "
                   f"({ad.min_sufficient_days_per_week} journées)")
        S.legend_below(fig, axes)
        w.fig(fig, "journees_suffisantes_par_semaine", "Distribution du nombre de journées suffisamment renseignées "
              "par semaine-tronçon.", legend_rows=1)
        w.table(share.reset_index().rename(columns={"n_sufficient_days": "journées suffisantes"}),
                "Distribution des journées suffisantes par semaine (part des semaines-tronçons)",
                "journees_suffisantes_distribution", formats={"PI": "pct", "PE": "pct"})


# --------------------------------------------------------------------------- interruptions
def _gaps(w) -> None:
    art = w.an.art
    gaps = art.p_parquet("quality/gaps.parquet", columns=["iu_ac", "start_index", "end_index", "length_h", "category",
                                                          "start_utc"])
    seg = art.p_parquet("topology/segments.parquet", columns=["iu_ac", "direction"])
    w.heading("Typologie, durée et simultanéité des interruptions")
    if gaps is None or seg is None or gaps.empty:
        w.unavailable("typologie des interruptions", "quality/gaps.parquet absent ou vide")
        return
    gcfg = art.settings.gaps
    gaps = gaps.merge(seg, on="iu_ac", how="left")
    gaps["année"] = pd.to_datetime(gaps["start_utc"], utc=True).dt.tz_convert(art.settings.time.source_timezone).dt.year
    t = gaps.groupby(["category", "direction"]).agg(interruptions=("length_h", "size"), heures=("length_h", "sum"),
                                                    durée_médiane_h=("length_h", "median"),
                                                    durée_p90_h=("length_h", lambda s: s.quantile(0.9)),
                                                    durée_max_h=("length_h", "max")).reset_index()
    t["part des heures"] = t["heures"] / t.groupby("direction")["heures"].transform("sum")
    t["category"] = t["category"].map(GAP_FR).fillna(t["category"])
    w.table(t, f"Interruptions par catégorie et par sens (courte ≤ {gcfg.short_max_hours} h, moyenne ≤ "
            f"{gcfg.medium_max_hours} h ; toutes années)", "interruptions_par_categorie",
            formats={"part des heures": "pct", "interruptions": "int", "heures": "int"}, index_columns=2)
    by_year = gaps.groupby(["année", "category"])["length_h"].agg(["size", "sum"]).unstack(fill_value=0)
    by_year.columns = [f"{GAP_FR.get(c, c)} ({'nombre' if a == 'size' else 'heures'})" for a, c in by_year.columns]
    w.table(by_year.reset_index(), "Interruptions par année et catégorie (nombre et heures)", "interruptions_par_annee")
    fig, axes = S.figure(1, 2, height=3.2)
    ax = axes[0, 0]
    edges = np.unique(np.round(np.logspace(0, np.log10(max(gaps["length_h"].max(), 2)), 30)))
    for c, g in gaps.groupby("category"):
        ax.hist(g["length_h"], bins=edges, histtype="step", lw=1.3, label=GAP_FR.get(c, c))
    ax.set_xscale("log")
    ax.set_yscale("log")
    S.labels(ax, "Durées", "durée de l'interruption (h, échelle log)", "interruptions (échelle log)")
    # Simultanéité : nombre de tronçons interrompus à chaque heure, par sens.
    n_t = int(gaps["end_index"].max()) + 1
    ax = axes[0, 1]
    simul = {}
    for d, g in gaps.groupby("direction"):
        diff = np.zeros(n_t + 1)
        np.add.at(diff, g["start_index"].to_numpy(), 1)
        np.add.at(diff, g["end_index"].to_numpy(), -1)
        simul[d] = np.cumsum(diff)[:n_t]
        vals, counts = np.unique(simul[d], return_counts=True)
        ax.plot(vals, 100 * np.cumsum(counts[::-1])[::-1] / n_t, color=S.DIRECTION.get(d), label=f"sens {d}")
    ax.set_yscale("log")
    S.labels(ax, "Simultanéité", "tronçons interrompus simultanément (≥ x)", "part des heures (%, log)")
    S.suptitle(fig, "Durée et simultanéité des interruptions", "toutes catégories, tous tronçons PI / PE, période "
               "de développement")
    S.legend_below(fig, axes)
    w.fig(fig, "interruptions_duree_simultaneite", "Distribution des durées d'interruption par catégorie (gauche) et "
          "part des heures où au moins x tronçons d'un même sens sont interrompus simultanément (droite).",
          legend_rows=1)
    rows = []
    for d, s in simul.items():
        n_ring = int((seg["direction"] == d).sum())
        rows.append({"sens": d, "tronçons": n_ring, "heures ≥ 1 interrompu": (s >= 1).mean(),
                     "heures ≥ 10 interrompus": (s >= 10).mean(), "heures ≥ 50 % interrompus": (s >= n_ring / 2).mean(),
                     "heures 100 % interrompus": (s >= n_ring).mean(), "moyenne simultanée": s.mean(),
                     "maximum simultané": s.max()})
    w.table(pd.DataFrame(rows), "Simultanéité des interruptions (part des heures de la grille)",
            "simultaneite_interruptions", formats={c: "pct" for c in ["heures ≥ 1 interrompu", "heures ≥ 10 interrompus",
                                                                       "heures ≥ 50 % interrompus",
                                                                       "heures 100 % interrompus"]})


# --------------------------------------------------------------------------- statut des semaines
def _week_status(w) -> None:
    art = w.an.art
    st = art.csv("weekly/coverage/week_status_by_year.csv")
    w.heading("Semaines admissibles, reconstruites, utilisées et exclues ; comparaison avec la règle D19")
    if st is None:
        w.unavailable("statut des unités-semaines", "weekly/coverage/week_status_by_year.csv absent")
        return
    tab = st.copy()
    for c in ["admissible_before_reconstruction", "used_for_training", "used_reconstructed", "excluded", "legacy_usable"]:
        if c in tab:
            tab[f"part {c}"] = tab[c] / tab["n_unit_weeks"]
    w.table(tab[["approach", "iso_year", "n_unit_weeks", "admissible_before_reconstruction", "used_for_training",
                 "used_reconstructed", "excluded", "legacy_usable", "part admissible_before_reconstruction",
                 "part used_reconstructed", "part excluded", "part legacy_usable"]].rename(columns={
                     "part admissible_before_reconstruction": "part admissibles", "part used_reconstructed":
                     "part reconstruites", "part excluded": "part exclues", "part legacy_usable": "part D19"}),
            "Statut des unités-semaines par approche et année ISO (effectifs et parts)", source="weekly/coverage/"
            "week_status_by_year.csv", formats={"part admissibles": "pct", "part reconstruites": "pct",
                                                "part exclues": "pct", "part D19": "pct"}, index_columns=2)
    fig, axes = S.figure(1, 2, height=3.2)
    for ax, (a, g) in zip(axes[0], st.groupby("approach")):
        g = g[g["n_unit_weeks"] > 0]
        x = g["iso_year"].astype(str)
        ax.plot(x, 100 * g["used_for_training"] / g["n_unit_weeks"], marker="o", color=S.STRATEGY["A"],
                label="utilisées (politique de l'exécution)")
        ax.plot(x, 100 * g["legacy_usable"] / g["n_unit_weeks"], marker="s", color="#888888", ls="--",
                label="utilisables, règle D19")
        ax.plot(x, 100 * g["used_reconstructed"] / g["n_unit_weeks"], marker=".", color=S.STRATEGY["B"],
                label="utilisées et partiellement reconstruites")
        ax.set_ylim(0, 105)
        S.labels(ax, f"Approche {S.APPROACH_LABEL.get(a, a)}", "année ISO", "unités-semaines (%)")
    S.suptitle(fig, "Semaines exploitables : politique adaptative et règle historique D19",
               "part des unités-semaines de l'année ISO (2026 : semaine 1 tronquée au bord de la grille)")
    S.legend_below(fig, axes, ncol=3)
    w.fig(fig, "semaines_adaptative_vs_d19", "Part des unités-semaines utilisées pour l'apprentissage selon la "
          "politique de l'exécution et selon l'ancienne règle D19.", legend_rows=1)
    tot = st.groupby("approach")[["n_unit_weeks", "used_for_training", "legacy_usable"]].sum()
    for a, r in tot.iterrows():
        w.an.findings[f"used_weeks_{a}"] = int(r["used_for_training"])
        w.an.findings[f"legacy_weeks_{a}"] = int(r["legacy_usable"])
    w.p("; ".join(f"approche {S.APPROACH_LABEL.get(a, a)} : {int(r['used_for_training'])} unités-semaines utilisées "
                  f"contre {int(r['legacy_usable'])} selon la règle D19 ({pct(r['used_for_training'] / r['n_unit_weeks'])}"
                  f" contre {pct(r['legacy_usable'] / r['n_unit_weeks'])} des unités-semaines)"
                  for a, r in tot.iterrows()) + ".")
    rs = art.csv("weekly/coverage/exclusion_reasons_by_year.csv")
    if rs is not None:
        piv = rs.pivot_table(index=["approach", "reason"], columns="iso_year", values="n", fill_value=0)
        shares = piv / piv.groupby(level="approach").transform("sum")
        w.table(piv.reset_index(), "Motifs d'utilisation et d'exclusion par année (unités-semaines)",
                source="weekly/coverage/exclusion_reasons_by_year.csv", index_columns=2)
        fig, axes = S.figure(1, 2, height=3.4)
        for ax, a in zip(axes[0], piv.index.get_level_values(0).unique()):
            sub = shares.loc[a]
            sub = sub[[c for c in sub.columns]]
            bottom = np.zeros(sub.shape[1])
            for i, (reason, row) in enumerate(sub.iterrows()):
                ax.bar(sub.columns.astype(str), 100 * row.to_numpy(), bottom=bottom, label=reason,
                       color=["#2b8a3e", "#74b816", "#e67700", "#c92a2a", "#868e96", "#5f3dc4"][i % 6])
                bottom += 100 * row.to_numpy()
            S.labels(ax, f"Approche {S.APPROACH_LABEL.get(a, a)}", "année ISO", "unités-semaines (%)")
        S.suptitle(fig, "Motifs d'utilisation et d'exclusion des unités-semaines", "part des unités-semaines de "
                   "l'année ISO, par motif")
        S.legend_below(fig, axes, ncol=3)
        w.fig(fig, "motifs_par_annee", "Répartition des unités-semaines par motif d'utilisation ou d'exclusion.",
              legend_rows=2)
