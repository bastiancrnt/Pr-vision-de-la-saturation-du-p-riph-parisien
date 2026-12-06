"""Caractérisation des interruptions réellement observées sur les tronçons cibles (section 4).

Tout est calculé sur les observations réelles (aucune valeur reconstruite n'est comptée comme observée,
sauf dans les colonnes explicitement suffixées `_after_current_reconstruction`).
Les couvertures « P1 » sont recalculées avec les fonctions mêmes du pipeline (`weekly_unit_table`) :
mêmes définitions, mêmes dénominateurs, mêmes seuils.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from periph.quality.panel import run_lengths
from periph.recovery.data import RecoveryData
from periph.recovery.descriptors import ring_missing_share, ring_week_features, segment_week_features
from periph.weekly.aggregation import CellData, weekly_unit_table

GAP_CLASS_BINS = [0, 1, 6, 23, 47, 167, np.inf]
GAP_CLASS_LABELS = ["isolee_1h", "courte_2_6h", "intra_jour_7_23h", "jour_24_47h", "multi_jours_48_167h",
                    "semaine_ou_plus_168h"]
SIMUL_BINS = [-0.001, 0.0, 0.05, 0.2, 0.5, 0.9, 0.999, 1.0]
SIMUL_LABELS = ["0", "0-5%", "5-20%", "20-50%", "50-90%", "90-<100%", "100%"]


@dataclass
class Typology:
    tables: dict[str, pd.DataFrame]
    segment_weeks: pd.DataFrame      # descripteurs réels par tronçon-semaine (+ P1, reconstruction actuelle)
    ring_weeks: pd.DataFrame         # descripteurs réels par cercle-semaine (+ P1)
    gaps: pd.DataFrame


def gap_table(data: RecoveryData) -> pd.DataFrame:
    """Une ligne par interruption (suite maximale d'heures sans observation valide) d'un tronçon cible."""
    kt = data.k_t
    closed = data.closed_all[:, data.tcols]
    n_t = kt.shape[0]
    frames = []
    for j in range(kt.shape[1]):
        starts, ends = run_lengths(~np.isfinite(kt[:, j]))
        if not len(starts):
            continue
        cc = np.r_[0, np.cumsum(closed[:, j])]
        frames.append(pd.DataFrame({"col_t": j, "start_index": starts, "end_index": ends, "length_h": ends - starts,
                                    "n_closed_h": cc[ends] - cc[starts]}))
    g = pd.concat(frames, ignore_index=True)
    g["iu_ac"] = data.t_segments[g["col_t"]]
    g["direction"] = data.t_direction[g["col_t"]]
    g["has_closure"] = g["n_closed_h"] > 0
    g["touches_grid_edge"] = (g["start_index"] == 0) | (g["end_index"] == n_t)
    tl = data.grid.times_local[g["start_index"].to_numpy()]
    g["start_local"] = tl
    g["year"] = tl.year
    g["month"] = tl.month
    g["dow"] = tl.dayofweek
    g["hour"] = tl.hour
    g["gap_class"] = pd.cut(g["length_h"], GAP_CLASS_BINS, labels=GAP_CLASS_LABELS)
    return g


def _missing_by(data: RecoveryData, key: np.ndarray, name: str) -> pd.DataFrame:
    """Heures manquantes / attendues des tronçons cibles par modalité d'une clé de ligne, et par sens."""
    miss = ~np.isfinite(data.k_t)
    rows = []
    for d in data.directions:
        m = miss[:, data.ring_t_cols[d]].sum(axis=1)
        n = len(data.ring_t_cols[d])
        u, inv = np.unique(key, return_inverse=True)
        rows.append(pd.DataFrame({name: u, "direction": d, "missing_cells": np.bincount(inv, weights=m),
                                  "expected_cells": np.bincount(inv) * n}))
    out = pd.concat(rows, ignore_index=True)
    out["missing_share"] = out["missing_cells"] / out["expected_cells"]
    return out


def pipeline_weekly_tables(data: RecoveryData, k_obs: np.ndarray, k_rec: np.ndarray) -> pd.DataFrame:
    """Agrégation hebdomadaire du pipeline (fonction réutilisée telle quelle), approches ring et segment."""
    c = data.settings.weekly_forecast.coverage
    cells = CellData(data.grid, data.t_segments, data.t_direction, k_obs, k_rec)
    return pd.concat([weekly_unit_table(cells, data.tindex, a, c.min_spatial_coverage, c.min_week_coverage)
                      for a in ("ring", "segment")], ignore_index=True)


def episodes(share: np.ndarray, threshold: float, data: RecoveryData, label: str) -> pd.DataFrame:
    """Épisodes contigus où la part de tronçons manquants atteint le seuil."""
    starts, ends = run_lengths(share >= threshold)
    if not len(starts):
        return pd.DataFrame()
    peak = np.array([share[s:e].max() for s, e in zip(starts, ends)])
    tl = data.grid.times_local
    return pd.DataFrame({"scope": label, "threshold": threshold, "start_local": tl[starts],
                         "end_local": tl[ends - 1] + pd.Timedelta(hours=1), "duration_h": ends - starts,
                         "max_missing_share": peak, "year": tl[starts].year})


def ring_week_reason(rw: pd.DataFrame, min_week: float) -> np.ndarray:
    """Motif principal d'une semaine-cercle non utilisable en P1 (approche par cercle)."""
    general = rw["hours_missing_ge90pct"] >= 0.1 * rw["n_hours_expected"]
    return np.select(
        [rw["p1_usable"], rw["truncated"], general, rw["cell_coverage"] >= min_week],
        ["utilisable", "semaine_tronquee_bord_grille", "panne_generale_du_cercle",
         "pannes_partielles_simultanees_(couverture_cellulaire_ok)"],
        default="deficit_cellulaire")


def segment_week_reason(sw: pd.DataFrame) -> np.ndarray:
    """Motif principal d'un tronçon-semaine non utilisable en P1."""
    return np.select(
        [sw["p1_usable"], sw["truncated"], sw["n_observed"] == 0, sw["n_full_missing_days"] >= 1,
         sw["max_gap_h"] >= 24, sw["max_gap_h"] >= 7],
        ["utilisable", "semaine_tronquee_bord_grille", "semaine_entierement_manquante", "journees_entieres_manquantes",
         "interruption_longue_sans_journee_entiere", "interruptions_intra_jour"],
        default="trous_disperses_courts")


def build_typology(data: RecoveryData, depth: int, peak_hours: tuple[int, ...]) -> Typology:
    c = data.settings.weekly_forecast.coverage
    w = data.weeks[["week_index", "iso_year", "iso_week", "week_start", "start_year", "truncated",
                    "vacation_week_category"]]
    tables: dict[str, pd.DataFrame] = {}

    gaps = gap_table(data)
    tables["gaps_by_class_year_direction"] = (gaps.groupby(["year", "direction", "gap_class"], observed=False)
                                              .agg(n_gaps=("length_h", "size"), missing_hours=("length_h", "sum"),
                                                   with_closure=("has_closure", "sum")).reset_index())
    tables["gaps_by_segment"] = (gaps.groupby(["iu_ac", "direction", "year"])
                                 .agg(n_gaps=("length_h", "size"), missing_hours=("length_h", "sum"),
                                      max_gap_h=("length_h", "max"), median_gap_h=("length_h", "median"))
                                 .reset_index())
    tables["gaps_duration_distribution"] = (gaps.groupby(["direction", "length_h"]).size()
                                            .rename("n_gaps").reset_index())
    tables["gaps_start_by_month_dow_hour"] = pd.concat(
        [gaps.groupby(k).size().rename("n_gaps").reset_index().rename(columns={k: "value"}).assign(key=k)
         for k in ("month", "dow", "hour")], ignore_index=True)

    tl = data.grid.times_local
    tables["missing_by_year"] = _missing_by(data, tl.year.to_numpy(), "year")
    tables["missing_by_year_month"] = _missing_by(data, (tl.year * 100 + tl.month).to_numpy(), "year_month")
    tables["missing_by_dow"] = _missing_by(data, data.dow, "dow")
    tables["missing_by_hour"] = _missing_by(data, data.hour, "hour")

    # journées : complètes, trous dispersés, partielles, entièrement manquantes
    obs = np.isfinite(data.k_t)
    d_start, _ = data.day_bounds
    day_obs = np.add.reduceat(obs.astype(np.int32), d_start, axis=0)
    prev = np.vstack([np.ones((1, obs.shape[1]), bool), obs[:-1]])
    first = np.zeros(obs.shape[0], bool)
    first[d_start] = True
    day_gaps = np.add.reduceat((~obs & (prev | first[:, None])).astype(np.int32), d_start, axis=0)
    n_rows = data.days["n_rows"].to_numpy()[:, None]
    miss = n_rows - day_obs
    cls = np.select([miss == 0, day_obs == 0, (day_gaps >= 2) & (miss <= 6), miss <= 3, miss <= 12],
                    ["complete", "entierement_manquante", "trous_disperses_<=6h", "1-3h_contigues", "4-12h"],
                    default="13-23h")
    day_frame = pd.DataFrame({"year": np.repeat(data.days["year"].to_numpy(), obs.shape[1]),
                              "direction": np.tile(data.t_direction, len(d_start)), "day_class": cls.ravel()})
    tables["segment_days_by_class"] = (day_frame.groupby(["year", "direction", "day_class"]).size()
                                       .rename("n_segment_days").reset_index())

    # semaines : descripteurs, P1 (fonction du pipeline), reconstruction actuelle
    sw = segment_week_features(data.k_all, data, depth, peak_hours, closed_t=data.closed_all[:, data.tcols])
    sw = sw.merge(w, on="week_index", how="left")
    pipe_obs = pipeline_weekly_tables(data, data.k_t, data.k_offline_t)
    pipe_rec = pipeline_weekly_tables(data, data.k_offline_t, data.k_offline_t)
    def seg_part(frame: pd.DataFrame, cols: dict[str, str]) -> pd.DataFrame:
        f = frame[frame["approach"] == "segment"]
        return (f[["week_start", "unit_id", *cols]].assign(iu_ac=f["unit_id"].astype(np.int64))
                .drop(columns="unit_id").rename(columns=cols))

    n_before = len(sw)
    sw = sw.merge(seg_part(pipe_obs, {"is_usable": "p1_usable", "k_mean_observed": "k_mean_observed",
                                      "temporal_coverage": "temporal_coverage_pipeline"}),
                  on=["week_start", "iu_ac"], how="left", validate="one_to_one")
    sw = sw.merge(seg_part(pipe_rec, {"temporal_coverage": "coverage_after_current_reconstruction",
                                      "is_usable": "usable_after_current_reconstruction"}),
                  on=["week_start", "iu_ac"], how="left", validate="one_to_one")
    if len(sw) != n_before or sw["p1_usable"].isna().any():
        raise ValueError("Tronçons-semaines non appariés entre descripteurs et agrégation du pipeline")
    sw["p1_usable"] = sw["p1_usable"].astype(bool)
    sw["usable_after_current_reconstruction"] = sw["usable_after_current_reconstruction"].astype(bool)
    sw["coverage_definition_mismatch"] = ~np.isclose(sw["coverage"], sw["temporal_coverage_pipeline"])
    sw["reason"] = segment_week_reason(sw)

    rw = ring_week_features(data.k_all, data, c.min_spatial_coverage, c.min_week_coverage)
    rw = rw.merge(w, on="week_index", how="left")
    ring_p1 = pipe_obs[pipe_obs["approach"] == "ring"].reset_index(drop=True)
    ring_rec = pipe_rec[pipe_rec["approach"] == "ring"].reset_index(drop=True)
    key = ["week_start", "unit_id"]
    rw = rw.merge(ring_p1[key + ["is_usable", "temporal_coverage", "k_mean_observed"]]
                  .rename(columns={"unit_id": "direction", "is_usable": "p1_usable",
                                   "temporal_coverage": "temporal_coverage_pipeline"}),
                  on=["week_start", "direction"], how="left")
    rw = rw.merge(ring_rec[key + ["temporal_coverage", "is_usable"]]
                  .rename(columns={"unit_id": "direction",
                                   "temporal_coverage": "temporal_coverage_after_current_reconstruction",
                                   "is_usable": "usable_after_current_reconstruction"}),
                  on=["week_start", "direction"], how="left")
    for col in ("p1_usable", "usable_after_current_reconstruction"):
        rw[col] = rw[col].fillna(False).astype(bool)
    rw["coverage_definition_mismatch"] = ~np.isclose(rw["temporal_coverage"], rw["temporal_coverage_pipeline"])
    rw["reason"] = ring_week_reason(rw, c.min_week_coverage)

    tables["segment_week_reasons_by_year"] = (sw.groupby(["start_year", "direction", "reason"]).size()
                                              .rename("n_segment_weeks").reset_index())
    tables["ring_week_reasons_by_year"] = (rw.groupby(["start_year", "direction", "reason"]).size()
                                           .rename("n_ring_weeks").reset_index())

    # simultanéité
    share = ring_missing_share(obs, data)
    sim = []
    for i, d in enumerate(data.directions):
        b = pd.cut(share[:, i], SIMUL_BINS, labels=SIMUL_LABELS)
        sim.append(pd.DataFrame({"year": tl.year, "direction": d, "share_bin": b}).groupby(
            ["year", "direction", "share_bin"], observed=False).size().rename("n_hours").reset_index())
    tables["simultaneous_missing_share_hours"] = pd.concat(sim, ignore_index=True)
    eps = [episodes(share[:, i], thr, data, d) for i, d in enumerate(data.directions) for thr in (0.2, 0.5, 0.9)]
    eps.append(episodes(share.min(axis=1), 0.5, data, "PI_et_PE"))
    tables["simultaneous_outage_episodes"] = pd.concat([e for e in eps if len(e)], ignore_index=True)

    tables.update(coverage_verification(data, sw, rw, pipe_obs))
    tables.update(diagnosis_by_year(sw, rw, gaps))
    return Typology(tables, sw, rw, gaps)


def coverage_verification(data: RecoveryData, sw: pd.DataFrame, rw: pd.DataFrame,
                          pipe_obs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Définitions et dénominateurs : part de semaines utilisables selon les conventions d'année et de bord."""
    c = data.settings.weekly_forecast.coverage
    rows = []
    for approach, frame in (("ring", rw), ("segment", sw)):
        for year_key in ("start_year", "iso_year"):
            for drop_trunc in (False, True):
                f = frame[~frame["truncated"]] if drop_trunc else frame
                g = f.groupby(year_key)
                out = pd.DataFrame({"n_units_weeks": g.size(), "p1_usable_share": g["p1_usable"].mean(),
                                    "usable_after_current_reconstruction_share":
                                        g["usable_after_current_reconstruction"].mean()})
                if approach == "ring":
                    out["alt_cell_coverage_ge_threshold_share"] = g["cell_coverage"].apply(
                        lambda s: (s >= c.min_week_coverage).mean())
                rows.append(out.reset_index().rename(columns={year_key: "year"})
                            .assign(approach=approach, year_convention=year_key, truncated_weeks_excluded=drop_trunc))
    verif = pd.concat(rows, ignore_index=True)

    # comparaison avec l'artefact du pipeline, s'il existe
    store_path = data.settings.paths.processed_dir / "weekly" / "units_weekly.parquet"
    comp = pd.DataFrame()
    if store_path.exists():
        stored = pd.read_parquet(store_path, columns=["approach", "unit_id", "week_start", "is_usable",
                                                      "temporal_coverage"])
        m = pipe_obs[["approach", "unit_id", "week_start", "is_usable", "temporal_coverage"]].merge(
            stored, on=["approach", "unit_id", "week_start"], how="outer", suffixes=("_recomputed", "_stored"),
            indicator=True)
        comp = pd.DataFrame([{
            "rows_recomputed": int((m["_merge"] != "right_only").sum()),
            "rows_stored": int((m["_merge"] != "left_only").sum()),
            "rows_only_one_side": int((m["_merge"] != "both").sum()),
            "is_usable_disagreements": int((m["is_usable_recomputed"] != m["is_usable_stored"])[m["_merge"] == "both"].sum()),
            "max_abs_coverage_difference": float((m["temporal_coverage_recomputed"] - m["temporal_coverage_stored"])
                                                 .abs().max()),
        }])
    definitions = pd.DataFrame([
        {"approach": "ring", "unit": "cercle (PI ou PE) x semaine ISO", "denominator_units": "2 cercles x semaines",
         "coverage": f"heures où >= {c.min_spatial_coverage:.0%} des tronçons sélectionnés du cercle sont observés / "
                     "heures locales attendues", "usable_if": f"temporal_coverage >= {c.min_week_coverage}"},
        {"approach": "segment", "unit": "tronçon x semaine ISO", "denominator_units": "tronçons sélectionnés x semaines",
         "coverage": "heures observées du tronçon / heures locales attendues",
         "usable_if": f"temporal_coverage >= {c.min_week_coverage}"},
        {"approach": "both", "unit": "année", "denominator_units": "",
         "coverage": "année = année civile du lundi (week_start) dans usable_week_share_by_year.csv ; "
                     "l'année ISO est publiée ici en parallèle",
         "usable_if": "semaines tronquées par le bord de la grille comptées comme non utilisables"},
    ])
    out = {"coverage_definitions": definitions, "coverage_verification_by_year": verif}
    if len(comp):
        out["coverage_vs_pipeline_artifact"] = comp
    return out


def diagnosis_by_year(sw: pd.DataFrame, rw: pd.DataFrame, gaps: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Éléments de comparaison entre années (dont 2023) : sans interprétation, chiffres uniquement."""
    seg_year = (sw.groupby(["start_year", "direction"])
                .agg(n_segment_weeks=("p1_usable", "size"), p1_usable_share=("p1_usable", "mean"),
                     mean_coverage=("coverage", "mean"), mean_full_missing_days=("n_full_missing_days", "mean"),
                     mean_n_gaps=("n_gaps", "mean"), mean_spatial_availability=("spatial_availability", "mean"),
                     mean_ring_simultaneous_share=("ring_simultaneous_share", "mean"))
                .reset_index())
    ring_year = (rw.groupby(["start_year", "direction"])
                 .agg(n_ring_weeks=("p1_usable", "size"), p1_usable_share=("p1_usable", "mean"),
                      mean_cell_coverage=("cell_coverage", "mean"),
                      mean_temporal_coverage=("temporal_coverage", "mean"),
                      mean_hours_missing_ge20pct=("hours_missing_ge20pct", "mean"),
                      mean_hours_missing_ge90pct=("hours_missing_ge90pct", "mean"),
                      mean_share_segments_week_ok=("share_segments_week_ok", "mean"))
                 .reset_index())
    flag = (rw["cell_coverage"] >= 0.9) & ~rw["p1_usable"].astype(bool)
    ring_year["share_cell_cov_ok_but_temporal_ko"] = (
        flag.groupby([rw["start_year"], rw["direction"]]).mean().reindex(
            pd.MultiIndex.from_frame(ring_year[["start_year", "direction"]])).to_numpy())
    # contribution des tronçons aux heures manquantes, par année
    contrib = (sw.groupby(["start_year", "iu_ac", "direction"])["n_missing_h"].sum().rename("missing_hours")
               .reset_index())
    contrib["share_of_year_missing"] = contrib["missing_hours"] / contrib.groupby("start_year")["missing_hours"].transform("sum")
    contrib["rank_in_year"] = contrib.groupby("start_year")["missing_hours"].rank(ascending=False, method="first")
    long_gaps = gaps[gaps["length_h"] >= 24].sort_values("length_h", ascending=False)
    return {"diagnosis_segment_weeks_by_year": seg_year, "diagnosis_ring_weeks_by_year": ring_year,
            "diagnosis_segment_contribution_by_year": contrib[contrib["rank_in_year"] <= 15],
            "diagnosis_long_gaps_ge24h": long_gaps[["iu_ac", "direction", "start_local", "length_h", "n_closed_h",
                                                    "year"]].head(500)}
