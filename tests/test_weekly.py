"""Prévision hebdomadaire : calendrier ISO, émissions, désagrégations, cohérence, versions, fuites."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from periph.config import ConfigError, HierarchyConfig, IssuanceConfig, load_settings
from periph.disaggregation.daily import normalize_by_week, week_blocks
from periph.disaggregation.hierarchy import fit_hierarchy, lookup
from periph.disaggregation.reconciliation import clip_preserving_mean
from periph.features.calendar import build_daily_calendar, french_public_holidays
from periph.modeling.splits import LeakageError
from periph.pipeline.steps import WEEKLY_TABLES, read_reconstruction, weekly_cells
from periph.weekly.calendar_weeks import day_attributes, week_table, weeks_of_iso_year
from periph.weekly.issuance import annual_issue, completed_weeks_mask, data_cutoff, target_weeks, weekly_issues
from periph.weekly.models import SameWeek, WeeklyRegression
from periph.weekly.revision import CorrectionSpec, correct, expand_variants
from periph.weekly.simulation import WeeklyInputs, simulate_year
from periph.weekly.versioning import (ForecastStore, ForecastStoreError, latest_as_of, versions_for_target)

TZ = "Europe/Paris"


def calendar(start="2019-12-23", end="2022-01-09"):
    vac = pd.DataFrame({"Description": ["Vacances d'Été"], "debut": [pd.Timestamp("2020-07-04")],
                        "fin": [pd.Timestamp("2020-09-01")]})
    daily, _ = build_daily_calendar(pd.Timestamp(start).date(), pd.Timestamp(end).date(),
                                    french_public_holidays(range(2019, 2023)), vac, vac.iloc[:0], vac.iloc[:0], 1)
    days = day_attributes(daily, TZ)
    return days, week_table(days)


# --------------------------------------------------------------------------- calendrier ISO
def test_iso_weeks_53_weeks_dst_and_categories():
    days, weeks = calendar()
    w2020 = weeks_of_iso_year(weeks, 2020)
    assert len(w2020) == 53 and len(weeks_of_iso_year(weeks, 2021)) == 52
    w53 = w2020.iloc[-1]
    assert w53["iso_week"] == 53 and w53["spans_two_years"] and w53["week_start"] == pd.Timestamp("2020-12-28")
    assert 0 < w2020["year_fraction"].min() and w2020["year_fraction"].max() < 1
    hours = weeks.set_index("week_start")["n_hours_expected"]
    assert hours[pd.Timestamp("2020-03-23")] == 167 and hours[pd.Timestamp("2020-10-19")] == 169
    assert set(hours.unique()) == {167, 168, 169}
    rentree = weeks[weeks["week_start"] == pd.Timestamp("2020-08-31")].iloc[0]
    assert rentree["vacation_week_category"] == "rentree" and rentree["is_rentree"]
    # Semaine de Noël 2020 : un férié (vendredi 25).
    xmas = weeks[weeks["week_start"] == pd.Timestamp("2020-12-21")].iloc[0]
    assert xmas["n_holidays_weekday"] == 1 and xmas["n_holidays_long_weekend"] == 1
    assert days.loc[days["date"] == pd.Timestamp("2020-12-25"), "day_type"].iloc[0] == "holiday"


# --------------------------------------------------------------------------- émissions
def test_issue_schedule_cutoffs_and_horizons():
    cfg = IssuanceConfig()
    assert data_cutoff(pd.Timestamp("2024-01-08 06:00"), cfg) == pd.Timestamp("2024-01-08")
    late = dataclasses.replace(cfg, publication_hour_local=8)
    assert data_cutoff(pd.Timestamp("2024-01-08 06:00"), late) == pd.Timestamp("2024-01-07")
    lag2 = dataclasses.replace(cfg, data_latency_days=2)
    assert data_cutoff(pd.Timestamp("2024-01-08 06:00"), lag2) == pd.Timestamp("2024-01-07")
    _, weeks = calendar("2023-12-18", "2025-01-12")
    yw = weeks_of_iso_year(weeks, 2024)
    ai = annual_issue(2024, cfg, TZ)
    assert ai.issue_local == pd.Timestamp("2023-12-31 06:00") and ai.cutoff_date == pd.Timestamp("2023-12-31")
    ta = target_weeks(ai, yw, None)
    assert len(ta) == 52 and ta["horizon_weeks"].tolist() == list(range(1, 53))
    issues = weekly_issues(2024, yw, cfg, TZ)
    third = issues[2]                                              # lundi 15 janvier, données jusqu'au 14
    tw = target_weeks(third, yw, 4)
    assert tw["week_start"].iloc[0] == pd.Timestamp("2024-01-15") and tw["horizon_weeks"].tolist() == [1, 2, 3, 4]
    assert completed_weeks_mask(yw["week_start"], third.cutoff_date).sum() == 2


# --------------------------------------------------------------------------- repli hiérarchique
def test_hierarchy_fallback_and_joint_profiles():
    rows = [{"seg": 1, "kind": "a", "hour": h, "v": 2.0} for h in range(3) for _ in range(5)]
    rows += [{"seg": 2, "kind": "a", "hour": h, "v": 9.0} for h in range(2)]         # heure 2 absente
    rows += [{"seg": s, "kind": "a", "hour": h, "v": 1.0} for s in (3, 4) for h in range(3) for _ in range(5)]
    table = fit_hierarchy(pd.DataFrame(rows), "v", [["seg", "kind"], ["kind"]], ["hour"], "mean", 3)
    vals, level = lookup(table, pd.DataFrame({"seg": [1, 2, 99], "kind": ["a", "a", "a"]}))
    assert level.tolist() == [0, 1, 1]
    np.testing.assert_allclose(vals[0], [2, 2, 2])
    # Le tronçon 2 n'a pas de profil complet : profil entier du niveau général (jamais un mélange).
    general = [(10 + 9 + 10) / 16, (10 + 9 + 10) / 16, (10 + 10) / 15]
    np.testing.assert_allclose(vals[1], general)
    np.testing.assert_allclose(vals[2], general)


def test_daily_normalization_preserves_weekly_mean():
    n_hours = np.array([24] * 6 + [23] + [24] * 7)
    coef = np.random.default_rng(0).uniform(0.5, 1.5, (14, 3))
    ws = pd.to_datetime(["2024-03-25"] * 7 + ["2024-04-01"] * 7)
    out = normalize_by_week(coef, n_hours, week_blocks(ws))
    for sl in (slice(0, 7), slice(7, 14)):
        np.testing.assert_allclose((out[sl] * n_hours[sl, None]).sum(0) / n_hours[sl].sum(), 1.0)


def test_clip_preserves_daily_mean():
    v = np.array([[50.0], [120.0], [90.0], [140.0], [130.0], [110.0]])
    out, infeasible = clip_preserving_mean(v, np.array([0, 3]), 0.0, 100.0)
    assert out.max() <= 100 and out.min() >= 0
    assert out[:3].mean() == pytest.approx(v[:3].mean())            # 86,7 : conservée, excédent réparti
    np.testing.assert_allclose(out[:3, 0], [60.0, 100.0, 100.0])    # excédent de 20 réparti sur 2 heures libres
    assert infeasible[:, 0].tolist() == [False, True]               # 2e jour : moyenne 126,7 > 100, signalé


# --------------------------------------------------------------------------- stratégie B
def test_multiplicative_and_additive_corrections():
    base = np.full((1, 6), 10.0)
    actual = np.array([[12.0, 11.0, 0, 0, 0, 0]])
    factor = np.ones((1, 6))
    ok = np.array([[True, True, False, False, False, False]])
    cols, h = np.arange(2, 6), np.arange(1, 5)
    mul, n = correct(base, actual, base * factor, factor, ok, 2, cols, h, CorrectionSpec("multiplicative", 2))
    np.testing.assert_allclose(mul, 10 * 23 / 20)
    assert n.tolist() == [2]
    add, _ = correct(base, actual, base * factor, factor, ok, 2, cols, h, CorrectionSpec("additive", 1))
    np.testing.assert_allclose(add, 11.0)                           # fenêtre 1 : dernière semaine seule
    dec, _ = correct(base, actual, base * factor, factor, ok, 2, cols, h,
                     CorrectionSpec("additive", 2, horizon_decay="exponential", decay_half_life_weeks=1))
    np.testing.assert_allclose(dec[0], 10 + 1.5 * 0.5 ** np.arange(4))
    # Les semaines non encore disponibles n'influencent jamais la correction.
    leaked = actual.copy()
    leaked[0, 2:] = 99.0
    again, _ = correct(base, leaked, base * factor, factor, ok | True, 2, cols, h, CorrectionSpec("multiplicative", 2))
    np.testing.assert_allclose(again, mul)
    none, n0 = correct(base, actual, base, factor, ok, 0, cols, h, CorrectionSpec("multiplicative", 4))
    np.testing.assert_allclose(none, 10.0)
    assert n0.tolist() == [0]
    names = [s.name for s in expand_variants([{"method": ["additive", "multiplicative"], "window_weeks": [1, 4]}])]
    assert len(names) == 4 and len(set(names)) == 4


# --------------------------------------------------------------------------- modèles A
def test_weekly_regression_seasonality_and_unseen_year_level():
    _, weeks = calendar("2019-12-23", "2022-01-09")
    w = weeks[weeks["iso_year"].isin([2020, 2021])].copy()
    w["unit_id"] = "PI"
    w["y"] = 20 * np.where(w["iso_year"] == 2021, 1.1, 1.0) * (1 + 0.2 * np.sin(2 * np.pi * w["year_fraction"]))
    model = WeeklyRegression("r", level="year_steps", fourier_harmonics=2, calendar_features=[], log_target=True,
                             ridge_alpha=1e-6, level_alpha=1e-6, min_weeks=10).fit(w)
    fitted = model.predict(w)
    np.testing.assert_allclose(fitted, w["y"], rtol=0.02)
    target = w[w["iso_year"] == 2021].assign(iso_year=2022)            # année sans données : niveau 2021
    np.testing.assert_allclose(model.predict(target), w.loc[w["iso_year"] == 2021, "y"], rtol=0.02)
    sw = SameWeek("s", n_years=1).fit(w)
    t53 = pd.DataFrame({"unit_id": ["PI"], "iso_year": [2022], "iso_week": [53], "week_start": [pd.Timestamp("2022-12-26")]})
    assert sw.predict(t53)[0] == pytest.approx(w.loc[w["iso_week"] == 53, "y"].iloc[0])


# --------------------------------------------------------------------------- versions
def test_forecast_store_is_append_only(tmp_path):
    from periph.weekly.versioning import FORECAST_COLUMNS
    row = {c: None for c in FORECAST_COLUMNS if c != "forecast_id"}
    base = dict(row, strategy="A", method="m", approach="ring", unit_id="PI", temporal_granularity="week",
                target_start=pd.Timestamp("2024-01-08"), issue_id="2024-annual-x", value=10.0,
                issue_time_utc=pd.Timestamp("2023-12-31 05:00", tz="UTC"), horizon_weeks=2)
    store = ForecastStore(tmp_path)
    store.write(pd.DataFrame([base]))
    with pytest.raises(ForecastStoreError):
        store.write(pd.DataFrame([dict(base, value=11.0)]))           # jamais d'écrasement
    rev = dict(base, strategy="B", issue_id="2024-weekly-y", value=12.0,
               issue_time_utc=pd.Timestamp("2024-01-01 05:00", tz="UTC"), horizon_weeks=1)
    store.write(pd.DataFrame([rev]))
    allv = store.read()
    assert len(allv) == 2 and allv["forecast_id"].is_unique
    assert len(versions_for_target(allv, "PI", pd.Timestamp("2024-01-08"))) == 2
    as_of = latest_as_of(allv, pd.Timestamp("2023-12-31 23:00", tz="UTC"))
    assert as_of["strategy"].tolist() == ["A"]


def test_validation_year_cannot_touch_backtest(weekly_project):
    _, path = weekly_project
    with pytest.raises(ConfigError):
        load_settings(path, ["weekly_forecast.validation_years=[2024]"])


# --------------------------------------------------------------------------- bout en bout (fixture weekly_run : conftest)
def test_weekly_pipeline_end_to_end(weekly_run):
    ctx, journal = weekly_run
    assert {e["step"] for e in journal} >= {"weekly_aggregation", "weekly_reconstruction", "weekly_simulation",
                                            "report"}
    assert ctx.settings.weekly_forecast.coverage_policy == "adaptive"
    for name in ("week_status_by_year.csv", "exclusion_reasons_by_year.csv", "training_weights_distribution.csv",
                 "policy_parameters.json", "reconstruction_method_usage.csv", "training_set_by_fit.csv"):
        assert ctx.outputs.exists(f"weekly/coverage/{name}"), name
    exp = ctx.outputs.read_json("experiment.json")
    assert exp["coverage_policy"] == "adaptive" and exp["n_weeks_used_segment"] > 0
    assert (ctx.settings.paths.runs_dir / "experiments.csv").exists()
    assert ctx.outputs.exists("rapport.pdf")
    store = ForecastStore(ctx.outputs.path("forecasts"))
    v = store.read()
    assert set(v["strategy"]) == {"A", "B", "C"} and set(v["approach"]) == {"ring", "segment"}
    a = v[v["strategy"] == "A"]
    # Prévision initiale : une seule version par cible, émise avant l'année, aucune donnée 2023.
    assert not a.duplicated(["method", "approach", "unit_id", "target_start"]).any()
    assert (pd.to_datetime(a["data_cutoff_utc"]) <= pd.Timestamp("2023-01-01", tz=TZ)).all()
    assert a.groupby(["method", "approach", "unit_id"]).size().eq(52).all()
    # Révisions : versions successives conservées, B dépend de A.
    b = v[v["strategy"] == "B"]
    assert (b["base_method"] == ctx.settings.weekly_forecast.correction.base_method).all()
    assert b.groupby(["method", "approach", "unit_id", "target_start"]).size().max() > 1
    assert (pd.to_datetime(v["data_cutoff_utc"]) <= pd.to_datetime(v["target_start"]).dt.tz_localize(TZ)).all()
    # Cohérence exacte entre niveaux.
    coh = ctx.outputs.read_csv("weekly/coherence_checks.csv")
    levels = coh[coh["check"].isin(["hourly_to_daily", "daily_to_weekly", "segments_to_ring"])]
    assert set(levels["check"]) == {"hourly_to_daily", "daily_to_weekly", "segments_to_ring"}
    assert (levels["max_abs_deviation_or_count"] < 1e-8).all()
    assert (coh.loc[coh["check"].isin(["hourly_below_min", "hourly_above_max"]), "max_abs_deviation_or_count"] == 0).all()
    # Évaluation : la rupture de niveau de mars 2023 (+15 %) est captée par les révisions.
    overall = ctx.outputs.read_csv("weekly/metrics/weekly_overall.csv")
    ov = overall[overall["target_iso_year"].astype(str) == "all"].set_index(["approach", "strategy", "method"])
    ref = ctx.settings.weekly_forecast.annual.reference_method
    for approach in ("ring", "segment"):
        assert ov.loc[(approach, "B", "mult_w4"), "mae"] < ov.loc[(approach, "A", ref), "mae"]
        assert ov.loc[(approach, "C", "refit_seasonal_calendar_anomaly"), "skill_mae"] > 0
    cells = ctx.outputs.read_csv("weekly/metrics/cells.csv")
    assert {"oracle"} <= set(cells["strategy"]) and {"hour", "day"} == set(cells["granularity"])
    assert {"annual", "1", "4", "13"} <= set(cells["horizon_group"].astype(str))
    rev = ctx.outputs.read_csv("weekly/metrics/revisions_by_horizon.csv")
    assert rev["share_improved"].between(0, 1).all()
    assert ctx.outputs.exists("weekly/2023/ring/hourly_profile_stats.csv")
    assert ctx.outputs.exists("weekly/2023/segment/daily_coefficient_stability.csv")
    report = ctx.outputs.path("report.md").read_text(encoding="utf-8")
    assert "Prévision hebdomadaire" in report
    assert "Semaines admissibles avant reconstruction" in report and "Distribution des poids" in report


@pytest.mark.parametrize("policy", ["legacy", "adaptive"])
def test_no_leakage_from_target_year_observations(weekly_run, policy):
    """Perturber les observations de 2023 ne change ni A, ni les profils ; B et C n'utilisent que le passé.

    Politique adaptative : la perturbation porte aussi sur les tables de reconstruction (semaines postérieures)."""
    ctx, _ = weekly_run
    s = ctx.settings
    w = dataclasses.replace(s.weekly_forecast, correction=dataclasses.replace(
        s.weekly_forecast.correction, variants=[{"method": "multiplicative", "window_weeks": 4}]))
    if policy == "legacy":
        w = dataclasses.replace(w, coverage_policy="legacy", target_series="observed")
    cells, tindex, weeks = weekly_cells(ctx)
    weekly = ctx.processed.read_parquet(WEEKLY_TABLES["weekly"])
    daily = ctx.processed.read_parquet(WEEKLY_TABLES["daily"])
    recon = read_reconstruction(ctx)

    def run(cells_, weekly_, daily_, recon_):
        inputs = WeeklyInputs(cells_, tindex, {a: g for a, g in weekly_.groupby("approach")},
                              {a: g for a, g in daily_.groupby("approach")}, weeks, TZ, s.periods.development_start,
                              recon_)
        return simulate_year(inputs, 2023, "ring", w, (0.0, 100.0))

    ref = run(cells, weekly, daily, recon)
    # Perturbation de tout ce qui suit le 2023-06-05 (lundi) : observations, agrégats et reconstructions.
    cut = pd.Timestamp("2023-06-05")
    rows = np.asarray(cells.grid.times_local >= cut)
    k2 = cells.k_obs.copy()
    k2[rows] *= 1.5
    cells2 = dataclasses.replace(cells, k_obs=k2, k_rec=np.where(rows[:, None], k2, cells.k_rec))
    weekly2 = weekly.copy()
    weekly2.loc[weekly2["week_start"] >= cut, "k_mean_observed"] *= 1.5
    daily2 = daily.copy()
    daily2.loc[daily2["date"] >= cut, "k_mean_observed"] *= 1.5
    recon2 = {}
    for name, tab in recon.items():
        tab = tab.copy()
        late = tab["week_start"] >= cut
        for c in ("k_mean_observed", "k_mean_adaptive", "k_mean_weekly_direct"):
            tab.loc[late, c] *= 1.5
        recon2[name] = tab
    pert = run(cells2, weekly2, daily2, recon2)
    key = ["strategy", "method", "unit_id", "target_start", "issue_sequence"]
    a, b = ref.forecasts.set_index(key)["value"], pert.forecasts.set_index(key)["value"]
    before = ref.forecasts.set_index(key)["data_cutoff_utc"] <= cut.tz_localize(TZ)
    np.testing.assert_allclose(a[before.to_numpy()], b[before.to_numpy()])
    assert not np.allclose(a[~before.to_numpy()], b[~before.to_numpy()])
    np.testing.assert_allclose(ref.shape.cell_shape, pert.shape.cell_shape)   # profils figés avant l'année
