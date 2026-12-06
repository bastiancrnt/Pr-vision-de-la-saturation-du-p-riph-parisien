"""Étapes du pipeline : chacune lit des artefacts, appelle les modules métier et écrit ses sorties.

Aucune logique métier ici : uniquement l'enchaînement (quelles données, quel module, où écrire).
Les artefacts partagés sont dans `paths.processed_dir` ; les sorties d'une exécution dans son dossier.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from periph.analysis.spatial_correlation import (lagged_pair_correlations, suggest_neighbour_depth,
                                                 summarize_by_distance)
from periph.artifacts import code_fingerprint, combine, file_fingerprint
from periph.config import Settings, adaptive_fit_end
from periph.evaluation.backtesting import evaluate_predictions, mark_common_set, run_folds
from periph.evaluation.weekly import cell_tables, matched_frame, revision_tables, weekly_tables
from periph.features.catalog import catalog_frame
from periph.features.calendar import (build_daily_calendar, compare_with_reference, french_public_holidays,
                                      hourly_calendar_features, load_vacation_periods)
from periph.grid import HourlyGrid, PanelMatrices
from periph.ingestion import load_observations
from periph.modeling.dataset import DatasetInputs, build_dataset
from periph.modeling.splits import LeakageError as LeakageError_
from periph.modeling.splits import (assert_development_only, backtest_fold, build_folds, preparation_window)
from periph.profiles import fit_profile, profile_matrix, weekly_slots
from periph.quality.cleaning import classify_observations, deduplicate, quality_summary
from periph.quality.panel import (build_panel, coverage_by_segment, detect_gaps, gap_summary, panel_from_arrays,
                                  panel_to_arrays)
from periph.quality.selection import select_segments
from periph.quality.states import ValueSource
from periph.reconstruction.evaluation import evaluate_reconstruction
from periph.reconstruction.methods import (ReconstructionModel, fit_reconstruction, offline_eligibility,
                                           reconstruct)
from periph.reporting import write_run_report
from periph.run_context import RunContext
from periph.topology import build_topology, check_against_observations, neighbour_columns, read_arcs
from periph.weekly.aggregation import (CellData, TimeIndex, build_time_index, daily_unit_table,
                                       weekly_unit_table)
from periph.weekly.calendar_weeks import day_attributes, week_table
from periph.weekly.simulation import WeeklyInputs, simulate_year
from periph.weekly.training_policy import build_policy_tables, reasons_by_year, status_by_year, weight_distribution
from periph.weekly.versioning import ForecastStore

log = logging.getLogger(__name__)

OBS_COLUMNS = ["iu_ac", "direction", "ts_utc", "k", "q", "etat_barre", "state", "q_missing", "q_out_of_range",
               "k_non_numeric", "q_non_numeric", "etat_barre_non_numeric"]


@dataclass(frozen=True)
class Step:
    name: str
    func: Callable[[RunContext], dict]
    description: str
    depends_on: tuple[str, ...] = ()
    sections: tuple[str, ...] = ()        # sections de configuration dont dépend le résultat
    inputs: tuple[str, ...] = ()          # fichiers lus directement : attribut de settings.paths, ou
                                          # chemin pointé « section.cle » (ex. selection.segments_file)
    modules: tuple[str, ...] = ()         # modules métier dont le code entre dans l'empreinte
    cacheable: bool = True                # False : sorties propres à l'exécution, toujours rejouée


# =========================================================================== helpers
def dev_grid(s: Settings) -> HourlyGrid:
    return HourlyGrid.from_local_dates(s.periods.development_start, s.periods.development_end, s.time.source_timezone)


def prep_rows(s: Settings, grid: HourlyGrid) -> np.ndarray:
    """Lignes de la période de préparation (avant toute validation)."""
    lo, hi = preparation_window(s)
    t = grid.times_utc
    return np.asarray((t >= lo) & (t < hi))


def load_panel(ctx: RunContext) -> PanelMatrices:
    return panel_from_arrays(ctx.processed.read_npz("panel.npz"))


def k_bounds(s: Settings) -> tuple[float, float]:
    return (s.quality.k_min, s.quality.k_max)


# =========================================================================== préparation
def step_ingest(ctx: RunContext) -> dict:
    s = ctx.settings
    res = load_observations(s)
    obs, dup_excl, dup_counts = deduplicate(res.observations, s.quality.dedup_value_columns)
    obs = classify_observations(obs, s.quality)
    assert_development_only(obs["ts_utc"], s, "observations")
    exclusions = pd.concat([res.exclusions, dup_excl.assign(iu_ac=dup_excl["iu_ac"].astype("Int64"))],
                           ignore_index=True)
    counts = {**res.counts, **dup_counts, "observations_retained": len(obs)}
    by_reason = exclusions["reason"].value_counts().rename_axis("reason").reset_index(name="n_rows")
    reserved = res.counts.get("excluded_reserved_backtest_period", 0)
    by_reason = pd.concat([by_reason, pd.DataFrame([{"reason": "reserved_backtest_period (effectif seul)",
                                                     "n_rows": reserved}])], ignore_index=True)
    ctx.processed.write_parquet("observations.parquet", obs[OBS_COLUMNS])
    ctx.processed.write_parquet("quality/exclusions.parquet", exclusions)
    ctx.processed.write_csv("quality/exclusions_by_reason.csv", by_reason)
    ctx.processed.write_csv("quality/observation_states.csv", quality_summary(obs, s.time.source_timezone))
    ctx.processed.write_json("quality/ingest_counts.json", counts)
    return counts


def step_topology(ctx: RunContext) -> dict:
    s = ctx.settings
    topo = build_topology(read_arcs(s.paths.arcs), s.perimeter.direction_prefixes, s.topology.require_closed_rings)
    seg = topo.segments_table()
    nb = topo.neighbours(max_distance=max(r.size for r in topo.rings.values()))
    observed = ctx.processed.read_parquet("observations.parquet", columns=["iu_ac", "direction"]).drop_duplicates()
    check = check_against_observations(topo, observed)
    ctx.processed.write_parquet("topology/segments.parquet", seg)
    ctx.processed.write_parquet("topology/neighbours.parquet", nb)
    ctx.processed.write_csv("topology/issues.csv", topo.issues())
    ctx.processed.write_csv("topology/vs_observations.csv", check)
    summary = {f"ring_{d}_size": r.size for d, r in topo.rings.items()}
    summary.update({f"ring_{d}_closed": r.closed for d, r in topo.rings.items()})
    summary.update(check["issue"].value_counts().to_dict() if len(check) else {})
    ctx.processed.write_json("topology/summary.json", summary)
    return summary


def step_panel(ctx: RunContext) -> dict:
    s = ctx.settings
    seg = ctx.processed.read_parquet("topology/segments.parquet")
    obs = ctx.processed.read_parquet("observations.parquet", columns=["iu_ac", "ts_utc", "k", "q", "state"])
    n_outside = int((~obs["iu_ac"].isin(seg["iu_ac"])).sum())
    if n_outside:
        log.warning("%s observations de tronçons absents de la topologie ne sont pas placées dans le panel", n_outside)
    grid = dev_grid(s)
    panel = build_panel(obs, seg["iu_ac"].to_numpy(), grid)
    gaps = detect_gaps(panel, s.gaps)
    ctx.processed.write_npz("panel.npz", **panel_to_arrays(panel))
    ctx.processed.write_parquet("quality/gaps.parquet", gaps)
    ctx.processed.write_csv("quality/gaps_summary.csv", gap_summary(gaps))
    year = grid.times_local.year.to_numpy()
    cov = pd.concat([coverage_by_segment(panel, year == y).assign(year_local=y) for y in np.unique(year)])
    ctx.processed.write_csv("quality/coverage_by_segment_year.csv", cov)
    return {"grid_hours": len(grid), "segments": len(seg), "observations_outside_topology": n_outside,
            "cells_valid_share": float(np.isfinite(panel.k).mean()), "gaps": len(gaps)}


def step_selection(ctx: RunContext) -> dict:
    s = ctx.settings
    panel = load_panel(ctx)
    rows = prep_rows(s, panel.grid)
    cov = coverage_by_segment(panel, rows)
    seg = ctx.processed.read_parquet("topology/segments.parquet")
    table = select_segments(cov, seg, s.selection)
    ctx.processed.write_parquet("segments_selection.parquet", table)
    ctx.processed.write_csv("segments_selection.csv", table)
    return {"selected": int(table["selected"].sum()), "not_selected": int((~table["selected"]).sum()),
            **{f"selected_{d}": int(g["selected"].sum()) for d, g in table.groupby("direction")}}


def step_spatial_analysis(ctx: RunContext) -> dict:
    s = ctx.settings
    c = s.spatial.correlation
    panel = load_panel(ctx)
    rows = prep_rows(s, panel.grid)
    k = panel.k[rows]
    slots = weekly_slots(panel.grid)[rows]
    resid = k - profile_matrix(fit_profile(k, slots, np.ones(len(k), bool)), slots)
    nb = ctx.processed.read_parquet("topology/neighbours.parquet")
    pairs = lagged_pair_correlations(k, resid, panel.segments, nb, c.lags_hours, c.max_distance, c.min_common_hours)
    summary = summarize_by_distance(pairs)
    suggestion = suggest_neighbour_depth(summary, c.suggestion_min_residual_corr)
    ctx.processed.write_parquet("spatial/pair_correlations.parquet", pairs)
    ctx.processed.write_csv("spatial/correlation_by_distance_and_lag.csv", summary)
    out = {"suggested_depth": suggestion, "configured_depth": s.spatial.max_neighbour_distance,
           "threshold": c.suggestion_min_residual_corr}
    ctx.processed.write_json("spatial/neighbour_depth.json", out)
    log.info("Profondeur de voisinage suggérée %s (configurée : %d)", suggestion, s.spatial.max_neighbour_distance)
    return out


def step_reconstruction(ctx: RunContext) -> dict:
    s = ctx.settings
    r = s.reconstruction
    panel = load_panel(ctx)
    rows = prep_rows(s, panel.grid)
    nb = ctx.processed.read_parquet("topology/neighbours.parquet")
    dist = [d for d in range(-r.neighbour_max_distance, r.neighbour_max_distance + 1) if d != 0]
    slots = weekly_slots(panel.grid)
    model = fit_reconstruction(panel.k, slots, rows, neighbour_columns(panel.segments, nb, dist), r)
    gaps = ctx.processed.read_parquet("quality/gaps.parquet")
    eligible = offline_eligibility(panel, gaps, r.max_gap_hours)
    result = reconstruct(panel.k, panel.state, eligible, slots, model, r, k_bounds(s))
    model.save(ctx.processed.path("reconstruction/model.npz"))
    ctx.processed.write_npz("reconstruction/series.npz", k_offline=result.k_offline,
                            source_offline=result.source_offline, k_causal=result.k_causal,
                            source_causal=result.source_causal)
    names = {v.value: v.name.lower() for v in ValueSource}
    counts = {}
    for series, src in (("offline", result.source_offline), ("causal", result.source_causal)):
        vals, n = np.unique(src, return_counts=True)
        counts.update({f"{series}_{names[int(v)]}": int(c) for v, c in zip(vals, n)})
    # Par tronçon et sur la période de préparation : observé / reconstruit (hors ligne, causal) / manquant.
    by_seg = pd.DataFrame({"iu_ac": panel.segments, "n_hours": int(rows.sum()),
                           "n_observed_valid": np.isfinite(panel.k[rows]).sum(axis=0)})
    for series, src in (("offline", result.source_offline), ("causal", result.source_causal)):
        sub = src[rows]
        by_seg[f"n_reconstructed_{series}"] = (sub > ValueSource.OBSERVED).sum(axis=0)
        by_seg[f"n_missing_{series}"] = (sub == ValueSource.MISSING).sum(axis=0)
    ctx.processed.write_csv("reconstruction/by_segment_preparation.csv", by_seg)
    ctx.processed.write_json("reconstruction/summary.json", {
        "enabled": r.enabled, "max_gap_hours": r.max_gap_hours, **counts,
        "segments_without_neighbour_coefficient": int(np.isnan(model.beta).sum())})
    return counts


def step_reconstruction_evaluation(ctx: RunContext) -> dict:
    s = ctx.settings
    r = s.reconstruction
    panel = load_panel(ctx)
    rows = prep_rows(s, panel.grid)
    nb = ctx.processed.read_parquet("topology/neighbours.parquet")
    dist = [d for d in range(-r.neighbour_max_distance, r.neighbour_max_distance + 1) if d != 0]
    table = evaluate_reconstruction(panel.k[rows], weekly_slots(panel.grid)[rows],
                                    neighbour_columns(panel.segments, nb, dist), r, k_bounds(s), s.project.random_seed)
    ctx.processed.write_csv("reconstruction/evaluation.csv", table)
    return {"rows": len(table)}


def step_calendar(ctx: RunContext) -> dict:
    s = ctx.settings
    p = s.periods
    years = range(p.development_start.year, p.backtest_end.year + 1)
    holidays = french_public_holidays(years)
    periods, ascension, incomplete = load_vacation_periods(s.paths.vacations)
    daily, conflicts = build_daily_calendar(p.development_start - dt.timedelta(days=7),
                                            p.backtest_end, holidays, periods, incomplete, ascension,
                                            s.calendar.back_to_school_days_before)
    ctx.processed.write_parquet("calendar/daily.parquet", daily)
    ctx.processed.write_csv("calendar/vacation_conflicts.csv", conflicts)
    out = {"days": len(daily), "holidays": int(daily["is_holiday"].sum()), "conflicts": len(conflicts)}
    if s.paths.holidays_reference is not None and s.paths.holidays_reference.exists():
        diff = compare_with_reference(holidays, s.paths.holidays_reference)
        ctx.processed.write_csv("calendar/holidays_vs_reference.csv", diff)
        out["holiday_differences_vs_reference"] = len(diff)
        if len(diff):
            log.warning("Fériés calculés et fichier de référence diffèrent sur %d dates", len(diff))
    return out


# =========================================================================== datasets
def dataset_inputs(ctx: RunContext, panel: PanelMatrices, series: dict[str, np.ndarray],
                   selection: pd.DataFrame) -> DatasetInputs:
    """Assemble les entrées du dataset (profil ajusté sur la seule période de préparation)."""
    s = ctx.settings
    profile = fit_profile(panel.k, weekly_slots(panel.grid), prep_rows(s, panel.grid))
    observed_src = np.where(np.isfinite(panel.k), ValueSource.OBSERVED, ValueSource.MISSING).astype(np.int8)
    if s.dataset.input_series == "causal":
        k_input, input_src = series["k_causal"], series["source_causal"]
    else:
        k_input, input_src = panel.k, observed_src
    if s.dataset.train_on_reconstructed_targets:
        k_target, target_src = series["k_offline"], series["source_offline"]
    else:
        k_target, target_src = panel.k, observed_src
    daily = ctx.processed.read_parquet("calendar/daily.parquet")
    return DatasetInputs(
        grid=panel.grid, segments=panel.segments, segment_table=selection,
        neighbours=ctx.processed.read_parquet("topology/neighbours.parquet"),
        k_observed=panel.k, k_input=k_input, input_source=input_src, k_target=k_target, target_source=target_src,
        profile=profile, calendar=hourly_calendar_features(panel.grid.times_local, daily))


def write_scenario_dataset(ctx: RunContext, inputs: DatasetInputs, scenario_name: str, name: str,
                           row_filter: np.ndarray) -> int:
    """Construit le dataset année cible par année cible et l'écrit en un Parquet."""
    s = ctx.settings
    sc = s.scenario(scenario_name)
    years = inputs.grid.times_local.year.to_numpy()
    path = ctx.processed.path(name)
    tmp = path.with_name(path.name + ".tmp")
    writer, n_rows, features = None, 0, None
    try:
        for y in np.unique(years[row_filter]):
            ds = build_dataset(inputs, sc, s.temporal, s.spatial, s.dataset, row_filter=row_filter & (years == y))
            if ds.frame.empty:
                continue
            table = pa.Table.from_pandas(ds.frame, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
                features = ds.features
            writer.write_table(table.cast(writer.schema))
            n_rows += len(ds.frame)
        if writer is not None:
            writer.close()
            tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    if features is not None:
        ctx.processed.write_csv(name.replace(".parquet", "_features.csv"), catalog_frame(features))
    return n_rows


def step_datasets(ctx: RunContext) -> dict:
    s = ctx.settings
    panel = load_panel(ctx)
    series = ctx.processed.read_npz("reconstruction/series.npz")
    selection = ctx.processed.read_parquet("segments_selection.parquet")
    inputs = dataset_inputs(ctx, panel, series, selection)
    out = {}
    for name in s.dataset.scenarios:
        out[name] = write_scenario_dataset(ctx, inputs, name, f"datasets/{name}.parquet",
                                           np.ones(len(panel.grid), bool))
        log.info("Dataset %s : %s lignes", name, f"{out[name]:,}")
    return out


# =========================================================================== modèles
def feature_names(ctx: RunContext, scenario: str) -> list[str]:
    cat = ctx.processed.read_csv(f"datasets/{scenario}_features.csv")
    return cat["name"].tolist()


def save_evaluation(ctx: RunContext, prefix: str, scenario: str, pred: pd.DataFrame) -> pd.DataFrame:
    s = ctx.settings
    tables = evaluate_predictions(pred, s.evaluation)
    if s.evaluation.save_predictions:
        ctx.outputs.write_parquet(f"{prefix}/predictions/{scenario}.parquet", pred)
    for name, table in tables.items():
        ctx.outputs.write_csv(f"{prefix}/metrics/{scenario}/{name}.csv", table)
    return tables["overall"]


def step_train_evaluate(ctx: RunContext) -> dict:
    s = ctx.settings
    folds = build_folds(s)
    overall = []
    for scenario in s.dataset.scenarios:
        frame = ctx.processed.read_parquet(f"datasets/{scenario}.parquet")
        assert_development_only(frame["target_ts_utc"], s, f"dataset {scenario}")
        pred = run_folds(frame, feature_names(ctx, scenario), folds, s.models,
                         s.dataset.train_on_reconstructed_targets, s.project.random_seed)
        del frame
        if pred.empty:
            continue
        overall.append(save_evaluation(ctx, "cv", scenario, mark_common_set(pred)))
    table = pd.concat(overall, ignore_index=True) if overall else pd.DataFrame()
    ctx.outputs.write_csv("cv/metrics_overall.csv", table)
    return {"rows": len(table)}


def step_report(ctx: RunContext) -> dict:
    path = write_run_report(ctx)
    return {"report": str(path)}


# =========================================================================== prévision hebdomadaire
WEEKLY_TABLES = {"weekly": "weekly/units_weekly.parquet", "daily": "weekly/units_daily.parquet"}
RECON_DIR = "weekly_reconstruction"
RECON_TABLES = ("segment_weeks", "ring_weeks", "segment_days", "ring_days", "cells")
# Sous-sections de configuration réellement utilisées par chaque étape (cache : D27).
AGGREGATION_SECTIONS = ("weekly_forecast.enabled", "weekly_forecast.spatial_approaches", "weekly_forecast.coverage",
                        "time", "periods", "calendar", "quality")
RECONSTRUCTION_SECTIONS = ("weekly_forecast.enabled", "weekly_forecast.adaptive_coverage",
                           "weekly_forecast.adaptive_reconstruction", "weekly_forecast.validation_years",
                           "weekly_forecast.issuance", "weekly_forecast.history_start",
                           "weekly_forecast.coverage.min_spatial_coverage", "time", "periods", "calendar", "quality",
                           "project.random_seed")
WEEKLY_SECTIONS = ("weekly_forecast", "time", "periods", "calendar", "quality")    # version de configuration des prévisions
RECOVERY_MODULES = ("periph.recovery.adaptive", "periph.recovery.hourly_methods", "periph.recovery.daily_methods",
                    "periph.recovery.data", "periph.recovery.config", "periph.weekly.coverage_policy",
                    "periph.weekly.aggregation", "periph.weekly.calendar_weeks", "periph.profiles", "periph.topology",
                    "periph.analysis.spatial_correlation", "periph.grid")


def weekly_cells(ctx: RunContext) -> tuple[CellData, TimeIndex, pd.DataFrame]:
    """Cellules des tronçons sélectionnés (observé, observé + reconstruit), index temporel, semaines ISO."""
    s = ctx.settings
    panel = load_panel(ctx)
    series = ctx.processed.read_npz("reconstruction/series.npz")
    sel = ctx.processed.read_parquet("segments_selection.parquet")
    sel = sel[sel["selected"]].sort_values(["direction", "iu_ac"])
    cols = panel.columns(sel["iu_ac"].to_numpy())
    k_obs = panel.k[:, cols].astype("float64")
    k_off = series["k_offline"][:, cols].astype("float64")
    cells = CellData(panel.grid, sel["iu_ac"].to_numpy(np.int64), sel["direction"].astype(str).to_numpy(),
                     k_obs, np.where(np.isfinite(k_obs), k_obs, k_off))
    days = day_attributes(ctx.processed.read_parquet("calendar/daily.parquet"), s.time.source_timezone)
    weeks = week_table(days)
    return cells, build_time_index(panel.grid, days, weeks), weeks


def step_weekly_aggregation(ctx: RunContext) -> dict:
    s = ctx.settings
    w = s.weekly_forecast
    if not w.enabled:
        return {"enabled": False}
    cells, tindex, weeks = weekly_cells(ctx)
    c = w.coverage
    approaches = sorted(set(w.spatial_approaches) | ({"segment"} if "ring" in w.spatial_approaches else set()))
    weekly = pd.concat([weekly_unit_table(cells, tindex, a, c.min_spatial_coverage, c.min_week_coverage)
                        for a in approaches], ignore_index=True)
    daily = pd.concat([daily_unit_table(cells, tindex, a, c.min_spatial_coverage, c.min_day_coverage)
                       for a in approaches], ignore_index=True)
    assert_development_only(pd.DatetimeIndex(weekly["week_start"]).tz_localize(s.time.source_timezone),
                            s, "agrégation hebdomadaire")
    ctx.processed.write_parquet("weekly/calendar_weeks.parquet", weeks)
    ctx.processed.write_parquet(WEEKLY_TABLES["weekly"], weekly)
    ctx.processed.write_parquet(WEEKLY_TABLES["daily"], daily)
    usable = weekly.groupby(["approach", weekly["week_start"].dt.year])["is_usable"].mean().unstack()
    ctx.processed.write_csv("weekly/usable_week_share_by_year.csv", usable.reset_index())
    return {"segments": len(cells.segments), "weeks": int(weekly["week_start"].nunique()),
            **{f"usable_weeks_share_{a}": float(g["is_usable"].mean()) for a, g in weekly.groupby("approach")}}


def adaptive_fit_window(s: Settings) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Lignes d'ajustement de la reconstruction adaptative : [début de l'historique, date limite de la première
    prévision initiale simulée) en UTC. Aucune donnée postérieure n'entre dans les paramètres (D24)."""
    tz = s.time.source_timezone
    start = s.weekly_forecast.history_start or s.periods.development_start
    return (pd.Timestamp(start).tz_localize(tz).tz_convert("UTC"),
            pd.Timestamp(adaptive_fit_end(s)).tz_localize(tz).tz_convert("UTC"))


def recovery_inputs(ctx: RunContext):
    """Matrices de reconstruction (tous tronçons PI/PE, tronçons sélectionnés, calendrier, lignes d'ajustement)."""
    from periph.recovery.data import recovery_data_from_store
    return recovery_data_from_store(ctx.settings, ctx.processed, adaptive_fit_window(ctx.settings), with_offline=False)


def run_adaptive_reconstruction(s: Settings, data) -> dict[str, pd.DataFrame]:
    from periph.recovery.adaptive import reconstruct_adaptive
    w = s.weekly_forecast
    return reconstruct_adaptive(data, w.adaptive_coverage, w.adaptive_reconstruction, w.coverage.min_spatial_coverage,
                                pd.Timestamp(adaptive_fit_end(s)))


def step_weekly_reconstruction(ctx: RunContext) -> dict:
    """Admissibilité (19 h / 4 jours) et reconstruction adaptative des semaines (D23-D24)."""
    s = ctx.settings
    w = s.weekly_forecast
    if not (w.enabled and w.adaptive_reconstruction.enabled):
        return {"enabled": False}
    data = recovery_inputs(ctx)
    tables = run_adaptive_reconstruction(s, data)
    for name in RECON_TABLES:
        ctx.processed.write_parquet(f"{RECON_DIR}/{name}.parquet", tables[name])
    ctx.processed.write_csv(f"{RECON_DIR}/method_usage.csv", tables["method_usage"])
    summary = tables["summary"].iloc[0].to_dict()
    ctx.processed.write_json(f"{RECON_DIR}/summary.json", summary)
    return {k: v for k, v in summary.items() if not k.endswith("seconds")}


def read_reconstruction(ctx: RunContext) -> dict[str, pd.DataFrame] | None:
    if not ctx.processed.exists(f"{RECON_DIR}/segment_weeks.parquet"):
        return None
    return {n: ctx.processed.read_parquet(f"{RECON_DIR}/{n}.parquet") for n in ("segment_weeks", "ring_weeks")}


def write_coverage_outputs(ctx: RunContext, policy: dict[str, pd.DataFrame], weekly: dict[str, pd.DataFrame]) -> dict:
    """Paramètres et effets de la politique de couverture : statuts, motifs, poids, méthodes (D23-D27)."""
    s = ctx.settings
    w = s.weekly_forecast
    o = ctx.outputs
    wd = s.to_dict()["weekly_forecast"]
    o.write_json("weekly/coverage/policy_parameters.json", {
        "coverage_policy": w.coverage_policy, "target_series": w.target_series,
        "selection_min_valid_coverage": s.selection.min_valid_coverage, "legacy_coverage": wd["coverage"],
        **{k: wd[k] for k in ("adaptive_coverage", "adaptive_reconstruction", "reliability", "usage")},
        "adaptive_fit_end": str(adaptive_fit_end(s))})
    # Référence : effectifs de la politique historique D19 sur les mêmes agrégations.
    legacy = build_policy_tables(dataclasses.replace(w, coverage_policy="legacy", target_series="observed"),
                                 weekly, None)
    status = status_by_year(policy, legacy)
    o.write_csv("weekly/coverage/week_status_by_year.csv", status)
    o.write_csv("weekly/coverage/exclusion_reasons_by_year.csv", reasons_by_year(policy))
    o.write_csv("weekly/coverage/training_weights_distribution.csv", weight_distribution(policy))
    o.write_parquet("weekly/coverage/unit_weeks_policy.parquet", pd.concat(policy.values(), ignore_index=True))
    if ctx.processed.exists(f"{RECON_DIR}/method_usage.csv"):
        o.write_csv("weekly/coverage/reconstruction_method_usage.csv", ctx.processed.read_csv(f"{RECON_DIR}/method_usage.csv"))
        o.write_json("weekly/coverage/reconstruction_summary.json", ctx.processed.read_json(f"{RECON_DIR}/summary.json"))
    tot = status.groupby("approach")[["n_unit_weeks", "admissible_before_reconstruction", "used_for_training",
                                       "used_reconstructed"]].sum()
    return {f"{k}_{a}": int(v) for a, row in tot.iterrows() for k, v in row.items()}


def step_weekly_simulation(ctx: RunContext) -> dict:
    """Simulation des émissions (A, B, C) sur les années de validation, versions et évaluation."""
    s = ctx.settings
    w = s.weekly_forecast
    if not w.enabled:
        return {"enabled": False}
    t_start = time.perf_counter()
    lo, hi = preparation_window(s)
    first = min(w.validation_years)
    if hi > pd.Timestamp(dt.date.fromisocalendar(first, 1, 1)).tz_localize(s.time.source_timezone):
        raise LeakageError_(f"Sélection des tronçons ajustée au-delà du début de l'année simulée {first}")
    cells, tindex, weeks = weekly_cells(ctx)
    weekly = ctx.processed.read_parquet(WEEKLY_TABLES["weekly"])
    daily = ctx.processed.read_parquet(WEEKLY_TABLES["daily"])
    weekly_by = {a: g for a, g in weekly.groupby("approach")}
    recon = read_reconstruction(ctx)
    policy = build_policy_tables(w, weekly_by, recon)
    coverage_summary = write_coverage_outputs(ctx, policy, weekly_by)
    inputs = WeeklyInputs(cells, tindex, weekly_by, {a: g for a, g in daily.groupby("approach")}, weeks,
                          s.time.source_timezone, s.periods.development_start, recon, policy)
    bounds = k_bounds(s) if w.disaggregation.clip_to_bounds else None
    store = ForecastStore(ctx.outputs.path("forecasts"))
    config_version = s.section_fingerprint(*WEEKLY_SECTIONS, "selection", "reconstruction")[:12]
    matched, cell_frames, coherence, training = [], [], [], []
    for year in w.validation_years:
        results = []
        for approach in w.spatial_approaches:
            res = simulate_year(inputs, year, approach, w, bounds)
            profile_version = combine(config_version, str(res.annual_issue.cutoff_date))[:12]
            store.write(res.forecasts.assign(config_version=config_version, profile_version=profile_version,
                                             run_id=ctx.run_id))
            for name, table in res.diagnostics.items():
                ctx.outputs.write_csv(f"weekly/{year}/{approach}/{name}.csv", table)
            coherence.append(res.diagnostics["coherence_reference"].assign(year=year, approach=approach))
            training.append(res.diagnostics["training_set"].assign(year=year, approach=approach))
            matched.append(matched_frame(res.forecasts, res.actuals, w.annual.reference_method, s.evaluation))
            results.append(res)
        k_year = cells.k_obs[results[0].shape.rows]
        cell_frames.append(cell_tables(results, k_year, w.evaluation.cell_horizons_weeks, s.evaluation, bounds,
                                       w.coverage.min_day_coverage))
        del results
    m = pd.concat(matched, ignore_index=True)
    for name, table in {**weekly_tables(m, w.evaluation.cell_horizons_weeks), **revision_tables(m)}.items():
        ctx.outputs.write_csv(f"weekly/metrics/{name}.csv", table)
    ctx.outputs.write_csv("weekly/metrics/cells.csv", pd.concat(cell_frames, ignore_index=True))
    ctx.outputs.write_csv("weekly/coverage/training_set_by_fit.csv", pd.concat(training, ignore_index=True))
    coh = pd.concat(coherence, ignore_index=True)
    ctx.outputs.write_csv("weekly/coherence_checks.csv", coh)
    versions = store.read()
    out = {"forecast_rows": len(versions), "issues": int(versions["issue_id"].nunique()),
           "max_coherence_deviation": float(coh.loc[coh["check"].isin(
               ["hourly_to_daily", "daily_to_weekly", "segments_to_ring"]), "max_abs_deviation_or_count"].max()),
           **coverage_summary}
    write_experiment_record(ctx, out, time.perf_counter() - t_start, policy)
    return out


def write_experiment_record(ctx: RunContext, summary: dict, seconds: float, policy: dict[str, pd.DataFrame]) -> None:
    """Traçabilité d'une expérience (D27) : `experiment.json` + une ligne dans `runs_dir/experiments.csv`."""
    s = ctx.settings
    o = ctx.outputs
    meta = o.read_json("run_metadata.json") if o.exists("run_metadata.json") else {}
    overall = o.read_csv("weekly/metrics/weekly_overall.csv")
    overall = overall[overall["target_iso_year"].astype(str) == "all"]
    metrics = {}
    for (a, st), g in overall.groupby(["approach", "strategy"]):
        best = g.sort_values("mae").iloc[0]
        metrics[f"mae_{a}_{st}_best"] = float(best["mae"])
        metrics[f"method_{a}_{st}_best"] = str(best["method"])
    ref = s.weekly_forecast.annual.reference_method
    for a, g in overall[(overall["strategy"] == "A") & (overall["method"] == ref)].groupby("approach"):
        metrics[f"mae_{a}_A_reference"] = float(g["mae"].iloc[0])
    used = {a: t[t["train_ok"]] for a, t in policy.items()}
    record = {
        "run_id": ctx.run_id, "finished_at": dt.datetime.now().isoformat(timespec="seconds"),
        "config_fingerprint": s.section_fingerprint(*s.to_dict().keys()),
        "weekly_config_version": s.section_fingerprint(*WEEKLY_SECTIONS, "selection", "reconstruction")[:12],
        "coverage_policy": s.weekly_forecast.coverage_policy, "target_series": s.weekly_forecast.target_series,
        "git_commit": meta.get("git", {}).get("commit"), "git_dirty": meta.get("git", {}).get("dirty"),
        "data_version": file_fingerprint(s.paths.raw_observations),
        "code_version": code_fingerprint(("periph.weekly.simulation", "periph.weekly.training_policy",
                                          "periph.recovery.adaptive", "periph.weekly.models"))[:16],
        "simulation_seconds": round(seconds, 1),
        **{f"n_weeks_used_{a}": int(len(u)) for a, u in used.items()},
        **{f"reconstructed_week_share_{a}": float(u["reconstructed"].mean()) if len(u) else 0.0 for a, u in used.items()},
        **{f"reconstructed_cell_share_{a}": float(u["reconstructed_cell_share"].mean()) if len(u) else 0.0
           for a, u in used.items()},
        **metrics, **{k: v for k, v in summary.items() if isinstance(v, (int, float))}}
    o.write_json("experiment.json", {**record, "config": s.to_dict()})
    registry = s.paths.runs_dir / "experiments.csv"
    row = pd.DataFrame([record])
    if registry.exists():
        row = pd.concat([pd.read_csv(registry, encoding="utf-8-sig"), row], ignore_index=True)
    tmp = registry.with_name(registry.name + ".tmp")
    row.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(registry)


# =========================================================================== backtest final
def step_final_backtest(ctx: RunContext) -> dict:
    """Backtest sur la période réservée, avec les paramètres de préparation figés en développement.

    Rien n'est réajusté avec les données réservées : sélection des tronçons, coefficients de
    reconstruction et profils proviennent des artefacts de développement.
    """
    s = ctx.settings
    fold = backtest_fold(s)  # lève une erreur si non autorisé
    path = s.paths.backtest_observations
    if path is None:
        raise FileNotFoundError("paths.backtest_observations n'est pas renseigné")
    res = load_observations(s, path=path, include_backtest=True)
    bt, _, _ = deduplicate(res.observations, s.quality.dedup_value_columns)
    bt = classify_observations(bt, s.quality)
    t = bt["ts_utc"]
    bt = bt[(t >= fold.valid_start) & (t < fold.valid_end)]
    dev = ctx.processed.read_parquet("observations.parquet", columns=["iu_ac", "ts_utc", "k", "q", "state"])
    obs = pd.concat([dev, bt[["iu_ac", "ts_utc", "k", "q", "state"]]], ignore_index=True)
    seg = ctx.processed.read_parquet("topology/segments.parquet")
    grid = HourlyGrid.from_local_dates(s.periods.development_start, s.periods.backtest_end, s.time.source_timezone)
    panel = build_panel(obs, seg["iu_ac"].to_numpy(), grid)
    gaps = detect_gaps(panel, s.gaps)
    model = ReconstructionModel.load(ctx.processed.path("reconstruction/model.npz"))
    rec = reconstruct(panel.k, panel.state, offline_eligibility(panel, gaps, s.reconstruction.max_gap_hours),
                      weekly_slots(grid), model, s.reconstruction, k_bounds(s))
    series = {"k_offline": rec.k_offline, "source_offline": rec.source_offline,
              "k_causal": rec.k_causal, "source_causal": rec.source_causal}
    selection = ctx.processed.read_parquet("segments_selection.parquet")
    inputs = dataset_inputs(ctx, panel, series, selection)
    t_all = grid.times_utc
    rows = np.asarray((t_all >= fold.train_start) & (t_all < fold.valid_end))
    overall = []
    for scenario in s.dataset.scenarios:
        name = f"backtest/datasets/{scenario}.parquet"
        write_scenario_dataset(ctx, inputs, scenario, name, rows)
        frame = ctx.processed.read_parquet(name)
        pred = run_folds(frame, feature_names(ctx, scenario), [fold], s.models,
                         s.dataset.train_on_reconstructed_targets, s.project.random_seed)
        if not pred.empty:
            overall.append(save_evaluation(ctx, "final_backtest", scenario, mark_common_set(pred)))
    table = pd.concat(overall, ignore_index=True) if overall else pd.DataFrame()
    ctx.outputs.write_csv("final_backtest/metrics_overall.csv", table)
    return {"rows": len(table)}


# =========================================================================== registre
PREPARATION = ("ingest", "topology", "panel", "selection", "spatial_analysis", "reconstruction",
               "reconstruction_evaluation", "calendar")

STEPS: dict[str, Step] = {st.name: st for st in [
    Step("ingest", step_ingest, "Chargement, déduplication, qualification des observations",
         sections=("time", "periods", "perimeter", "quality"), inputs=("raw_observations",),
         modules=("periph.ingestion", "periph.quality.cleaning", "periph.quality.states")),
    Step("topology", step_topology, "Reconstruction et validation des anneaux PI/PE", ("ingest",),
         sections=("perimeter", "topology"), inputs=("arcs",), modules=("periph.topology",)),
    Step("panel", step_panel, "Panel tronçon x heure, interruptions, couverture", ("ingest", "topology"),
         sections=("time", "periods", "gaps"), modules=("periph.quality.panel", "periph.grid")),
    Step("selection", step_selection, "Sélection des tronçons cibles (période de préparation)", ("panel",),
         sections=("selection", "splits"), inputs=("selection.segments_file",),
         modules=("periph.quality.selection", "periph.quality.panel")),
    Step("spatial_analysis", step_spatial_analysis, "Corrélations spatiales (période de préparation)",
         ("panel", "topology"), sections=("spatial", "splits"),
         modules=("periph.analysis.spatial_correlation", "periph.profiles")),
    Step("reconstruction", step_reconstruction, "Ajustement et application de la reconstruction",
         ("panel", "topology"), sections=("reconstruction", "splits", "quality"),
         modules=("periph.reconstruction.methods", "periph.profiles", "periph.topology", "periph.quality.states")),
    Step("reconstruction_evaluation", step_reconstruction_evaluation, "Évaluation par masquage",
         ("panel", "topology"), sections=("reconstruction", "splits", "project", "quality"),
         modules=("periph.reconstruction.evaluation", "periph.reconstruction.methods", "periph.profiles",
                  "periph.topology")),
    Step("calendar", step_calendar, "Calendrier : fériés, ponts, vacances, rentrée",
         sections=("periods", "calendar"), inputs=("vacations", "holidays_reference"),
         modules=("periph.features.calendar",)),
    Step("datasets", step_datasets, "Variables et datasets par scénario",
         ("panel", "selection", "reconstruction", "calendar", "topology"),
         sections=("temporal", "spatial", "dataset", "scenarios", "splits"),
         modules=("periph.modeling.dataset", "periph.modeling.targets", "periph.modeling.splits",
                  "periph.features.temporal", "periph.features.spatial", "periph.features.calendar",
                  "periph.features.catalog", "periph.profiles", "periph.topology", "periph.grid",
                  "periph.quality.states")),
    Step("train_evaluate", step_train_evaluate, "Validation chronologique des modèles", ("datasets",),
         cacheable=False),
    Step("weekly_aggregation", step_weekly_aggregation, "Agrégations journalières et hebdomadaires (cercles, tronçons)",
         ("panel", "selection", "reconstruction", "calendar"), sections=AGGREGATION_SECTIONS,
         modules=("periph.weekly.aggregation", "periph.weekly.calendar_weeks", "periph.grid")),
    Step("weekly_reconstruction", step_weekly_reconstruction,
         "Admissibilité (19 h / 4 jours) et reconstruction adaptative des semaines (date limite = fin de semaine)",
         ("panel", "selection", "topology", "calendar"), sections=RECONSTRUCTION_SECTIONS, modules=RECOVERY_MODULES),
    Step("weekly_simulation", step_weekly_simulation,
         "Prévision annuelle A, révisions B et C, désagrégation, versions et évaluation (années de validation)",
         ("weekly_aggregation", "weekly_reconstruction"), cacheable=False),
    Step("report", step_report, "Rapport de synthèse de l'exécution", cacheable=False),
    Step("final_backtest", step_final_backtest, "Backtest final (période réservée, sur autorisation)",
         PREPARATION + ("datasets",), cacheable=False),
]}

WEEKLY = ("weekly_aggregation", "weekly_reconstruction", "weekly_simulation")

GROUPS: dict[str, tuple[str, ...]] = {
    "all": PREPARATION + WEEKLY + ("report",),           # D18 : la prévision hebdomadaire est prioritaire
    "prepare": PREPARATION,
    "weekly": WEEKLY + ("report",),
    "hourly": ("datasets", "train_evaluate", "report"),   # scénarios H+1, H+3, H+24, day_ahead (en pause, D18)
    "features": ("calendar", "datasets"),
    "train": ("train_evaluate",),
    "evaluate": ("train_evaluate", "report"),
}
