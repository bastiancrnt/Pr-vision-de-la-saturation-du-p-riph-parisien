import dataclasses

import numpy as np
import pandas as pd
import pytest

from periph.config import DatasetConfig, ScenarioConfig, SpatialConfig, TemporalConfig
from periph.features.calendar import build_daily_calendar, french_public_holidays, hourly_calendar_features
from periph.grid import HourlyGrid
from periph.modeling.dataset import DatasetInputs, build_dataset
from periph.modeling.splits import (LeakageError, assert_development_only, backtest_fold, build_folds,
                                    fold_masks, preparation_window)
from periph.modeling.targets import anchor_indices
from periph.profiles import fit_profile, weekly_slots
from periph.quality.states import ValueSource
from periph.topology import build_topology
from tests.conftest import PE_IDS, PI_IDS, make_arcs, synthetic_k

EMPTY = pd.DataFrame(columns=["Description", "debut", "fin"])


# --------------------------------------------------------------------------- découpages
def test_folds_are_chronological_and_disjoint(settings):
    folds = build_folds(settings)
    times = pd.Series(pd.date_range("2023-01-01", "2023-05-01", freq="h", tz="UTC", inclusive="left"))
    for f in folds:
        train, valid = fold_masks(times, f)
        assert times[train].max() < times[valid].min()
        assert not (train & valid).any()
    prep_lo, prep_hi = preparation_window(settings)
    assert prep_hi <= min(f.valid_start for f in folds)


def test_backtest_period_is_guarded(settings):
    with pytest.raises(LeakageError):
        backtest_fold(settings)
    ts = pd.DatetimeIndex([pd.Timestamp("2023-05-10", tz="UTC")])
    with pytest.raises(LeakageError):
        assert_development_only(ts, settings, "test")


# --------------------------------------------------------------------------- ancres
def test_rolling_and_daily_anchors():
    grid = HourlyGrid.from_local_dates(pd.Timestamp("2024-03-28").date(), pd.Timestamp("2024-04-03").date(),
                                       "Europe/Paris")
    a = anchor_indices(ScenarioConfig("h3", "rolling", horizon_hours=3), grid)
    assert (np.arange(len(grid)) - a == 3).all()
    daily = ScenarioConfig("d", "daily", issue_hour_local=0)
    h = np.arange(len(grid)) - anchor_indices(daily, grid)
    day = grid.times_local.normalize()
    for d in day.unique()[1:]:
        hs = h[day == d]
        assert hs.min() == 1                         # première heure du jour : h = 1
        assert hs.max() == (23 if d == pd.Timestamp("2024-03-31") else 24)  # jour de 23 h (heure d'été)


# --------------------------------------------------------------------------- dataset
def make_inputs(k: np.ndarray, grid: HourlyGrid) -> DatasetInputs:
    segments = np.array(PI_IDS + PE_IDS)
    topo = build_topology(make_arcs(), {"PI": "PI_", "PE": "PE_"}, True)
    seg = topo.segments_table().set_index("iu_ac").loc[segments].reset_index()
    seg["selected"] = True
    seg.loc[seg["iu_ac"] == PE_IDS[5], "selected"] = False
    src = np.where(np.isfinite(k), ValueSource.OBSERVED, ValueSource.MISSING).astype(np.int8)
    hol = french_public_holidays([2023])
    daily, _ = build_daily_calendar(pd.Timestamp("2022-12-25").date(), pd.Timestamp("2023-12-31").date(),
                                    hol, EMPTY, EMPTY, EMPTY, 1)
    slots = weekly_slots(grid)
    return DatasetInputs(grid=grid, segments=segments, segment_table=seg, neighbours=topo.neighbours(6),
                         k_observed=k, k_input=k, input_source=src, k_target=k, target_source=src,
                         profile=fit_profile(k, slots, np.arange(len(grid)) < 24 * 30),
                         calendar=hourly_calendar_features(grid.times_local, daily))


@pytest.fixture
def small_grid():
    return HourlyGrid.from_local_dates(pd.Timestamp("2023-01-01").date(), pd.Timestamp("2023-02-15").date(),
                                       "Europe/Paris")


def build(inputs, scenario):
    temporal = TemporalConfig(anchor_lags_hours=[0, 1], seasonal_periods_hours=[24, 168],
                              rolling_windows_hours=[3, 24], rolling_statistics=["mean", "std"],
                              change_lags_hours=[1])
    return build_dataset(inputs, scenario, temporal, SpatialConfig(max_neighbour_distance=2, neighbour_lags_hours=[0, 1]),
                         DatasetConfig())


@pytest.mark.parametrize("scenario", [ScenarioConfig("h1", "rolling", horizon_hours=1),
                                      ScenarioConfig("h6", "rolling", horizon_hours=6),
                                      ScenarioConfig("da", "daily", issue_hour_local=0)])
def test_features_do_not_depend_on_data_after_anchor(small_grid, scenario):
    """Test de fuite : perturber toutes les mesures postérieures à une date ne change aucune variable
    des lignes dont l'ancre est antérieure à cette date (profil exclu : ajusté sur période fixe)."""
    k = synthetic_k(small_grid.times_utc, 12).astype(np.float32)
    ds = build(make_inputs(k, small_grid), scenario)
    cut = 24 * 30
    k2 = k.copy()
    k2[cut:] = k2[cut:] * 3 + 7
    ds2 = build(make_inputs(k2, small_grid), scenario)
    cutoff = small_grid.times_utc[cut]
    a = ds.frame.loc[ds.frame["anchor_ts_utc"] < cutoff].reset_index(drop=True)
    b = ds2.frame.loc[ds2.frame["anchor_ts_utc"] < cutoff].reset_index(drop=True)
    features = [f.name for f in ds.features if f.availability != "fitted_on_preparation"]
    pd.testing.assert_frame_equal(a[features], b[features])
    late = a["target_ts_utc"] >= cutoff   # la cible, elle, change bien
    assert late.any() and not np.allclose(a.loc[late, "target_k"], b.loc[late, "target_k"])


def test_dataset_contracts(small_grid):
    k = synthetic_k(small_grid.times_utc, 12).astype(np.float32)
    k[100:110, 0] = np.nan
    ds = build(make_inputs(k, small_grid), ScenarioConfig("h3", "rolling", horizon_hours=3))
    f = ds.frame
    assert (f["horizon_h"] == 3).all()
    assert ((f["target_ts_utc"] - f["anchor_ts_utc"]) == pd.Timedelta(hours=3)).all()
    assert PE_IDS[5] not in set(f["iu_ac"])                     # tronçon non retenu : pas de cible
    assert f["target_k"].notna().all() and f["target_is_observed"].all()
    row = f[f["iu_ac"] == PI_IDS[0]].iloc[200]
    t = small_grid.positions(pd.DatetimeIndex([row["target_ts_utc"]]))[0]
    assert np.isclose(row["k_lag_a0"], k[t - 3, 0]) and np.isclose(row["k_lag_a1"], k[t - 4, 0])
    assert np.isclose(row["nb_d+1_lag0"], k[t - 3, 1])          # voisin aval = position suivante
    assert np.isclose(row["k_seasonal_24h"], k[t - 24, 0])


def test_reconstructed_targets_are_excluded_by_default(small_grid):
    k = synthetic_k(small_grid.times_utc, 12).astype(np.float32)
    inputs = make_inputs(k, small_grid)
    src = inputs.target_source.copy()
    src[500:510, 0] = ValueSource.NEIGHBOUR_RESIDUAL
    ds = build(dataclasses.replace(inputs, target_source=src), ScenarioConfig("h1", "rolling", horizon_hours=1))
    times = small_grid.times_utc[500:510]
    assert not ((ds.frame["iu_ac"] == PI_IDS[0]) & ds.frame["target_ts_utc"].isin(times)).any()


# --------------------------------------------------------------------------- horizons (D15)
def test_day_ahead_differs_from_h24_and_issue_time_is_configurable():
    grid = HourlyGrid.from_local_dates(pd.Timestamp("2024-03-01").date(), pd.Timestamp("2024-03-10").date(),
                                       "Europe/Paris")
    t = np.arange(len(grid))
    h24 = t - anchor_indices(ScenarioConfig("h24", "rolling", horizon_hours=24), grid)
    assert (h24 == 24).all()                                       # H+24 : horizon fixe, ancre glissante
    eve = ScenarioConfig("da", "daily", issue_hour_local=18, issue_day_offset=-1)
    a = anchor_indices(eve, grid)
    day = grid.times_local.normalize()
    d = pd.Timestamp("2024-03-05")
    sel = day == d
    assert len(np.unique(a[sel])) == 1                             # une seule émission pour toutes les heures de J
    issue_local = grid.times_local[a[sel][0] + 1]                  # ancre = dernière heure close avant l'émission
    assert issue_local == pd.Timestamp("2024-03-04 18:00")
    assert (t - a)[sel].min() == 7 and (t - a)[sel].max() == 30    # J 00 h -> h = 7 ; J 23 h -> h = 30


def test_day_ahead_features_are_built_at_issue_time(small_grid):
    """Toutes les heures cibles d'un même jour partagent les variables observées (même instant d'émission)."""
    k = synthetic_k(small_grid.times_utc, 12).astype(np.float32)
    ds = build(make_inputs(k, small_grid), ScenarioConfig("da", "daily", issue_hour_local=18, issue_day_offset=-1))
    f = ds.frame[ds.frame["iu_ac"] == PI_IDS[0]]
    observed = [x.name for x in ds.features if x.availability == "observed_at_anchor"
                and not x.name.startswith("k_seasonal") and x.name != "k_anchor_anomaly"]
    one_day = f[f["target_ts_local"].dt.normalize() == pd.Timestamp("2023-02-01")]
    assert len(one_day) == 24 and one_day["anchor_ts_utc"].nunique() == 1
    assert (one_day[observed].nunique(dropna=False) == 1).all()
    assert (one_day["anchor_ts_utc"] < one_day["target_ts_utc"].min()).all()


# --------------------------------------------------------------------------- optimisation (calcul par lots)
@pytest.mark.parametrize("scenario", [ScenarioConfig("h24", "rolling", horizon_hours=24),
                                      ScenarioConfig("da", "daily", issue_hour_local=18, issue_day_offset=-1)])
def test_batched_build_equals_full_build(small_grid, scenario):
    """Construire par lots (fenêtre de calcul restreinte) donne exactement le dataset complet."""
    k = synthetic_k(small_grid.times_utc, 12).astype(np.float32)
    k[300:340, 2] = np.nan
    inputs = make_inputs(k, small_grid)
    full = build(inputs, scenario).frame
    week = small_grid.times_local.isocalendar().week.to_numpy()
    temporal = TemporalConfig(anchor_lags_hours=[0, 1], seasonal_periods_hours=[24, 168],
                              rolling_windows_hours=[3, 24], rolling_statistics=["mean", "std"], change_lags_hours=[1])
    spatial = SpatialConfig(max_neighbour_distance=2, neighbour_lags_hours=[0, 1])
    parts = [build_dataset(inputs, scenario, temporal, spatial, DatasetConfig(), row_filter=week == w).frame
             for w in np.unique(week)]
    batched = pd.concat([p for p in parts if len(p)], ignore_index=True)
    pd.testing.assert_frame_equal(full, batched, check_categorical=False)


# --------------------------------------------------------------------------- entraînement 2020-2021 (D17)
def test_training_start_floor_changes_training_only(settings):
    later = dataclasses.replace(settings, training=dataclasses.replace(settings.training,
                                                                       start_date=pd.Timestamp("2023-02-01").date()))
    base, cut = build_folds(settings), build_folds(later)
    assert preparation_window(settings) == preparation_window(later)          # préparation inchangée
    for b, c in zip(base, cut):
        assert c.train_start == pd.Timestamp("2023-02-01", tz="Europe/Paris").tz_convert("UTC")
        assert (b.valid_start, b.valid_end, b.train_end) == (c.valid_start, c.valid_end, c.train_end)
