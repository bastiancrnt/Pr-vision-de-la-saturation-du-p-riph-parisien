"""Reconstruction adaptative dans le pipeline (D23-D25) : trous synthétiques de `conftest.WEEKLY_GAPS`.

Admissibilité, journées entières reconstruites, semaine vide, heures équivalentes du cercle, conservation des
observations, date limite d'information (perturbation du futur), changement de paramètres, invalidation du cache.
"""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.conftest import PI_IDS, WEEKLY_GAPS
from periph.config import load_settings
from periph.quality.panel import panel_from_arrays
from periph.pipeline.runner import fingerprint
from periph.pipeline.steps import RECON_DIR, STEPS, WEEKLY_TABLES, recovery_inputs, run_adaptive_reconstruction

STEP = STEPS


def seg_week(t: pd.DataFrame, iu: int, day: str) -> pd.Series:
    d = pd.Timestamp(day).normalize()
    ws = d - pd.Timedelta(days=d.day_of_week)
    row = t[(t["unit_id"] == str(iu)) & (t["week_start"] == ws)]
    assert len(row) == 1
    return row.iloc[0]


@pytest.fixture(scope="module")
def recon(weekly_run):
    ctx, _ = weekly_run
    return {n: ctx.processed.read_parquet(f"{RECON_DIR}/{n}.parquet")
            for n in ("segment_weeks", "ring_weeks", "segment_days", "ring_days", "cells")}


@pytest.fixture(scope="module")
def recovery_data(weekly_run):
    ctx, _ = weekly_run
    return recovery_inputs(ctx)


def test_admissibility_of_synthetic_gaps(recon):
    seg = recon["segment_weeks"]
    two = seg_week(seg, *WEEKLY_GAPS["two_full_days"][:2])
    assert two["admissible"] and two["n_full_missing_days"] == 2 and two["n_sufficient_days"] == 5
    assert np.isfinite(two["k_mean_adaptive"])
    four = seg_week(seg, *WEEKLY_GAPS["four_days"][:2])
    assert not four["admissible"] and four["admissibility_reason"] == "insufficient_days"
    assert four["n_sufficient_days"] == 3 and np.isnan(four["k_mean_adaptive"])
    empty = seg_week(seg, *WEEKLY_GAPS["full_week"][:2])
    assert not empty["admissible"] and empty["admissibility_reason"] == "empty_week"


def test_full_missing_day_is_reconstructed_directly_not_as_24_observations(recon):
    iu, a, _ = WEEKLY_GAPS["two_full_days"]
    row = seg_week(recon["segment_weeks"], iu, a)
    assert row["n_days_knn"] + row["n_days_calendar_coefficient"] == 2
    assert row["n_hours_daily_direct"] == 48
    assert row["n_observed_hours"] == row["n_hours_expected"] - 48              # jamais comptées comme observées
    days = recon["segment_days"]
    d = days[(days["unit_id"] == str(iu)) & (days["date"].isin(pd.to_datetime(["2022-03-08", "2022-03-09"])))]
    assert (d["n_observed_hours"] == 0).all() and not d["sufficient"].any()
    assert d["day_status"].str.startswith("daily_direct").all() and np.isfinite(d["k_mean_adaptive"]).all()


def test_18_and_19_hour_days(recon):
    days = recon["segment_days"].set_index(["unit_id", "date"])
    iu = str(WEEKLY_GAPS["day_18h"][0])
    d18 = days.loc[(iu, pd.Timestamp("2022-10-04"))]
    d19 = days.loc[(iu, pd.Timestamp("2022-10-05"))]
    assert d18["n_observed_hours"] == 18 and not d18["sufficient"]
    assert d19["n_observed_hours"] == 19 and d19["sufficient"]


def test_ring_equivalent_hours_and_spatial_filter(recon, recovery_data, weekly_run):
    ring = recon["ring_weeks"]
    pi = ring[(ring["unit_id"] == "PI") & (ring["week_start"] == pd.Timestamp("2022-03-07"))].iloc[0]
    n = len(PI_IDS)
    assert pi["equivalent_observed_hours"] == pytest.approx(168 - 48 / n)
    assert pi["hours_any_segment_observed"] == 168 and pi["admissible"]
    pe = ring[(ring["unit_id"] == "PE") & (ring["week_start"] == pd.Timestamp("2022-06-13"))].iloc[0]
    assert pe["hours_any_segment_observed"] == 168 - 6 and pe["equivalent_observed_hours"] == pytest.approx(162)
    # Réactivation du filtre spatial horaire (0,9 > 5/6) : les 48 heures à 5 tronçons sur 6 ne comptent plus.
    ctx, _ = weekly_run
    w = ctx.settings.weekly_forecast
    cov = dataclasses.replace(w.adaptive_coverage, spatial_filter_min_share=0.9)
    from periph.recovery.adaptive import reconstruct_adaptive
    out = reconstruct_adaptive(recovery_data, cov, w.adaptive_reconstruction, w.coverage.min_spatial_coverage)
    r2 = out["ring_weeks"]
    pi2 = r2[(r2["unit_id"] == "PI") & (r2["week_start"] == pd.Timestamp("2022-03-07"))].iloc[0]
    assert pi2["equivalent_observed_hours"] == pytest.approx(120)
    assert pi2["n_sufficient_days"] == 5 and pi2["admissible"]


def test_observations_are_never_overwritten(recon, weekly_run):
    ctx, _ = weekly_run
    panel = panel_from_arrays(ctx.processed.read_npz("panel.npz"))
    cells = recon["cells"]
    times = pd.DatetimeIndex(panel.grid.times_utc)
    r = times.get_indexer(pd.DatetimeIndex(cells["ts_utc"]))
    c = pd.Index(panel.segments.astype(np.int64)).get_indexer(cells["iu_ac"])
    assert (r >= 0).all() and (c >= 0).all()
    assert np.isnan(panel.k[r, c]).all()                         # reconstruit uniquement là où rien n'est observé
    assert len(cells) > 0 and np.isfinite(cells["k_reconstructed"]).all()
    # Moyennes observées identiques à l'agrégation historique (mêmes cellules réelles).
    seg = recon["segment_weeks"]
    legacy = ctx.processed.read_parquet(WEEKLY_TABLES["weekly"])
    legacy = legacy[legacy["approach"] == "segment"]
    m = seg.merge(legacy[["unit_id", "week_start", "k_mean_observed"]], on=["unit_id", "week_start"],
                  suffixes=("", "_legacy"))
    assert len(m) > 100
    np.testing.assert_allclose(m["k_mean_observed"], m["k_mean_observed_legacy"], rtol=1e-6, equal_nan=True)


def test_information_limit_future_perturbation(recon, recovery_data, weekly_run):
    """Perturber les observations postérieures au 2023-06-05 ne change aucune semaine antérieure."""
    ctx, _ = weekly_run
    s = ctx.settings
    cut = pd.Timestamp("2023-06-05", tz=s.time.source_timezone).tz_convert("UTC")
    d = recovery_data
    k2 = d.k_all.copy()
    rows = np.asarray(d.grid.times_utc >= cut)
    k2[rows] = k2[rows] * 1.7 + 3.0
    pert = run_adaptive_reconstruction(s, dataclasses.replace(d, k_all=k2))
    ref = recon["segment_weeks"]
    p = pert["segment_weeks"]
    early = ref["week_start"] < pd.Timestamp("2023-06-05")
    cols = ["admissible", "k_mean_adaptive", "k_mean_weekly_direct", "n_days_knn", "n_cells_interpolation"]
    pd.testing.assert_frame_equal(ref.loc[early, cols].reset_index(drop=True),
                                  p.loc[early.to_numpy(), cols].reset_index(drop=True))
    # La semaine reconstruite juste avant la date (journée entière du 2023-06-01) est bien concernée par le test.
    wk = seg_week(ref, *WEEKLY_GAPS["full_day_2023"][:2])
    assert wk["admissible"] and wk["n_hours_daily_direct"] == 24
    late = seg_week(p, *WEEKLY_GAPS["gap_after_cut"][:2])
    assert late["k_mean_adaptive"] != pytest.approx(seg_week(ref, *WEEKLY_GAPS["gap_after_cut"][:2])["k_mean_adaptive"])


def test_coverage_parameter_changes(recovery_data, weekly_run):
    ctx, _ = weekly_run
    w = ctx.settings.weekly_forecast
    loose = dataclasses.replace(w.adaptive_coverage, min_sufficient_days_per_week=3, min_observed_hours_per_day=18.0)
    from periph.recovery.adaptive import reconstruct_adaptive
    out = reconstruct_adaptive(recovery_data, loose, w.adaptive_reconstruction, w.coverage.min_spatial_coverage)
    seg = out["segment_weeks"]
    assert seg_week(seg, *WEEKLY_GAPS["four_days"][:2])["admissible"]
    days = out["segment_days"].set_index(["unit_id", "date"])
    assert days.loc[(str(WEEKLY_GAPS["day_18h"][0]), pd.Timestamp("2022-10-04")), "sufficient"]
    strict = dataclasses.replace(w.adaptive_reconstruction, allow_full_day_reconstruction=False)
    out2 = reconstruct_adaptive(recovery_data, w.adaptive_coverage, strict, w.coverage.min_spatial_coverage)
    two = seg_week(out2["segment_weeks"], *WEEKLY_GAPS["two_full_days"][:2])
    assert not two["admissible"] and two["admissibility_reason"] == "full_day_reconstruction_disabled"


def test_policy_tables_used_by_simulation(weekly_run):
    ctx, _ = weekly_run
    pol = ctx.outputs.read_parquet("weekly/coverage/unit_weeks_policy.parquet")
    seg = pol[pol["approach"] == "segment"]
    four = seg_week(seg, *WEEKLY_GAPS["four_days"][:2])
    assert not four["train_ok"] and four["status"] == "excluded_not_admissible"
    two = seg_week(seg, *WEEKLY_GAPS["two_full_days"][:2])
    assert two["reconstructed"] and two["reason"] in ("used_reconstructed", "error_above_tolerance")
    assert (pol.loc[~pol["train_ok"], "weight"] == 0).all()
    status = ctx.outputs.read_csv("weekly/coverage/week_status_by_year.csv")
    assert {"admissible_before_reconstruction", "used_for_training", "used_reconstructed", "legacy_usable",
            "excluded"} <= set(status.columns)
    ts = ctx.outputs.read_csv("weekly/coverage/training_set_by_fit.csv")
    assert ts["fit"].str.startswith("A:").any() and ts["fit"].str.startswith("C:").any()
    assert (pd.to_datetime(ts.loc[ts["fit"].str.startswith("A:"), "last_week"]) < pd.Timestamp("2023-01-01")).all()


def test_cache_invalidates_only_affected_steps(weekly_run, weekly_project):
    ctx, _ = weekly_run
    _, path = weekly_project

    def fps(overrides):
        s = load_settings(path, overrides) if overrides else load_settings(path)
        c = SimpleNamespace(settings=s, processed=ctx.processed)
        return {n: fingerprint(c, STEP[n]) for n in ("weekly_aggregation", "weekly_reconstruction")}

    base = fps([])
    rel = fps(["weekly_forecast.reliability.error_filter.tolerance=0.7"])
    assert rel == base                                           # fiabilité : simulation seulement
    cov = fps(["weekly_forecast.adaptive_coverage.min_observed_hours_per_day=18"])
    assert cov["weekly_reconstruction"] != base["weekly_reconstruction"]
    assert cov["weekly_aggregation"] == base["weekly_aggregation"]
    leg = fps(["weekly_forecast.coverage.min_week_coverage=0.8"])
    assert leg["weekly_aggregation"] != base["weekly_aggregation"]
    assert leg["weekly_reconstruction"] == base["weekly_reconstruction"]
    knn = fps(["weekly_forecast.adaptive_reconstruction.knn.k=3"])
    assert knn["weekly_reconstruction"] != base["weekly_reconstruction"]
    assert not STEP["weekly_simulation"].cacheable
