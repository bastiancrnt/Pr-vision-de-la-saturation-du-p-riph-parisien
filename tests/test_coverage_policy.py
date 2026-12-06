"""Politique de couverture adaptative (D23) et politique d'utilisation (D25) : fonctions pures, données synthétiques."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from periph.config import AdaptiveCoverageConfig, ConfigError, WeeklyForecastConfig, load_settings
from periph.weekly.coverage_policy import (day_hour_threshold, ring_hour_weights, sufficient_days,
                                           week_admissibility)
from periph.weekly.training_policy import (adaptive_table, legacy_table, segment_error, weight_distribution,
                                           weights_from_error)

COV = AdaptiveCoverageConfig()


# --------------------------------------------------------------------------- journées et semaines
def test_day_with_18_hours_is_insufficient_and_19_is_sufficient():
    obs = np.array([[18], [19], [24], [0]])
    n = np.array([24, 24, 24, 24])
    assert sufficient_days(obs, n, COV)[:, 0].tolist() == [False, True, True, False]


def test_dst_days_threshold_proportional_or_absolute():
    np.testing.assert_allclose(day_hour_threshold(np.array([23, 24, 25]), COV), [19 * 23 / 24, 19, 19 * 25 / 24])
    # 23 h (printemps) : 19 h observées suffisent en proportionnel ; 25 h (automne) : 19 h ne suffisent pas.
    ok = sufficient_days(np.array([[19], [19]]), np.array([23, 25]), COV)[:, 0]
    assert ok.tolist() == [True, False]
    absolute = dataclasses.replace(COV, dst_day_threshold="absolute")
    np.testing.assert_allclose(day_hour_threshold(np.array([23, 25]), absolute), [19, 19])
    assert sufficient_days(np.array([[19], [19]]), np.array([23, 25]), absolute)[:, 0].tolist() == [True, True]


def test_week_with_3_days_excluded_4_days_admissible_and_empty_week():
    n_suff = np.array([[3, 4, 7, 0]])
    n_obs = np.array([[80, 96, 168, 0]])
    adm, reason = week_admissibility(n_suff, n_obs, np.array([False]), COV)
    assert adm[0].tolist() == [False, True, True, False]
    assert reason[0].tolist() == ["insufficient_days", "admissible", "admissible", "empty_week"]
    # Semaine tronquée par le bord de la grille : jamais admissible.
    adm_t, reason_t = week_admissibility(n_suff, n_obs, np.array([True]), COV)
    assert not adm_t.any() and set(reason_t[0]) == {"truncated_grid_edge"}


def test_parameter_changes_move_the_thresholds():
    n_suff = np.array([[3]])
    loose = dataclasses.replace(COV, min_sufficient_days_per_week=3)
    assert week_admissibility(n_suff, np.array([[80]]), np.array([False]), loose)[0][0, 0]
    obs18 = dataclasses.replace(COV, min_observed_hours_per_day=18.0)
    assert sufficient_days(np.array([[18]]), np.array([24]), obs18)[0, 0]


def test_full_days_can_be_forbidden():
    adm, reason = week_admissibility(np.array([[5]]), np.array([[120]]), np.array([False]), COV,
                                     np.array([[2]]), allow_full_days=False)
    assert not adm[0, 0] and reason[0, 0] == "full_day_reconstruction_disabled"
    assert week_admissibility(np.array([[5]]), np.array([[120]]), np.array([False]), COV, np.array([[2]]))[0][0, 0]


# --------------------------------------------------------------------------- maille cercle
def test_ring_equivalent_hours_binary_and_spatial_filter():
    share = np.array([1.0, 5 / 6, 0.5, 0.0])
    np.testing.assert_allclose(ring_hour_weights(share, COV), share)                       # pas de filtre
    np.testing.assert_allclose(ring_hour_weights(share, dataclasses.replace(COV, ring_hours="binary")),
                               [1, 1, 1, 0])
    filt = dataclasses.replace(COV, spatial_filter_min_share=0.8)                            # réactivation
    np.testing.assert_allclose(ring_hour_weights(share, filt), [1.0, 5 / 6, 0.0, 0.0])
    # 24 heures à 5/6 de tronçons observés : 20 heures équivalentes -> journée suffisante.
    eq = ring_hour_weights(np.full(24, 5 / 6), COV).sum()
    assert eq == pytest.approx(20) and sufficient_days(np.array([[eq]]), np.array([24]), COV)[0, 0]


def test_spatial_filter_is_off_by_default_and_configurable(weekly_project):
    _, path = weekly_project
    s = load_settings(path)
    assert s.weekly_forecast.adaptive_coverage.spatial_filter_min_share is None
    s2 = load_settings(path, ["weekly_forecast.adaptive_coverage.spatial_filter_min_share=0.8"])
    assert s2.weekly_forecast.adaptive_coverage.spatial_filter_min_share == 0.8


def test_config_validation_rejects_inconsistent_settings(weekly_project):
    _, path = weekly_project
    bad = ["weekly_forecast.adaptive_reconstruction.allow_full_week_reconstruction=true",
           "weekly_forecast.adaptive_coverage.min_observed_hours_per_day=30",
           "weekly_forecast.adaptive_coverage.min_sufficient_days_per_week=8",
           "weekly_forecast.adaptive_coverage.ring_hours=other",
           "weekly_forecast.reliability.error_filter.tolerance=-1"]
    for override in bad:
        with pytest.raises(ConfigError):
            load_settings(path, [override])
    with pytest.raises(ConfigError):     # cible adaptative impossible avec la politique historique
        load_settings(path, ["weekly_forecast.coverage_policy=legacy"])
    legacy = load_settings(path, ["weekly_forecast.coverage_policy=legacy", "weekly_forecast.target_series=observed"])
    assert legacy.weekly_forecast.coverage_policy == "legacy"


# --------------------------------------------------------------------------- politique d'utilisation
def recon_rows(**over) -> pd.DataFrame:
    """Tronçons-semaines synthétiques : complète, reconstruite (petite erreur), reconstruite (grosse), exclue."""
    base = {"approach": "segment", "unit_id": ["1", "1", "1", "1"], "direction": "PI", "iso_year": 2022,
            "iso_week": [10, 11, 12, 13], "week_start": pd.date_range("2022-03-07", periods=4, freq="7D"),
            "week_end": pd.date_range("2022-03-14", periods=4, freq="7D"), "n_hours_expected": 168,
            "n_closed_hours": 0, "admissible": [True, True, True, False],
            "admissibility_reason": ["admissible", "admissible", "admissible", "insufficient_days"],
            "n_cells_interpolation": [0, 3, 0, 0], "n_cells_spatial": [0, 0, 0, 0],
            "n_cells_calendar_profile": [0, 0, 110, 0], "n_cells_failed": 0, "n_hours_daily_direct": [0, 0, 0, 0],
            "sumsq_hours_knn": [0, 0, 0, 0], "sumsq_hours_calendar_coefficient": 0, "n_days_knn": 0,
            "n_days_calendar_coefficient": 0, "n_full_missing_days": [0, 0, 2, 4],
            "raw_coverage": [1.0, 165 / 168, 58 / 168, 0.4], "residual_coverage": [1.0, 1.0, 1.0, 0.0],
            "k_mean_adaptive": [20.0, 21.0, 22.0, np.nan], "k_mean_weekly_direct": [20.0, 21.0, 22.0, np.nan],
            "k_mean_observed": [20.0, 21.0, 22.5, 19.0]}
    base.update(over)
    return pd.DataFrame(base)


def test_error_proxy_filter_and_weights():
    w = WeeklyForecastConfig(validation_years=[2023])
    seg = recon_rows()
    err = segment_error(seg, w)
    assert err[0] == 0 and 0 < err[1] < 0.5 < err[2] and np.isnan(err[3])
    # Politique par défaut : filtre d'erreur 0,5 actif, sans pondération.
    t = adaptive_table(seg, err, w)
    assert t["train_ok"].tolist() == [True, True, False, False]
    assert t["reason"].tolist() == ["used_observed_complete", "used_reconstructed", "error_above_tolerance",
                                    "insufficient_days"]
    assert t["weight"].tolist() == [1.0, 1.0, 0.0, 0.0]
    # La semaine filtrée reste utilisable pour les corrections sur cellules observées (vérité réelle).
    assert t["corr_ok"].tolist() == [True, True, True, False]
    # Sans filtre : toutes les semaines admissibles sont retenues, poids 1.
    nofilt = dataclasses.replace(w, reliability=dataclasses.replace(
        w.reliability, error_filter=dataclasses.replace(w.reliability.error_filter, enabled=False)))
    t2 = adaptive_table(seg, err, nofilt)
    assert t2["train_ok"].tolist() == [True, True, True, False] and t2["weight"].tolist()[:3] == [1, 1, 1]
    # Pondération : poids < 1 pour la semaine à forte erreur, borné par min_weight.
    weighted = dataclasses.replace(nofilt, reliability=dataclasses.replace(
        nofilt.reliability, weighting=dataclasses.replace(nofilt.reliability.weighting, enabled=True)))
    t3 = adaptive_table(seg, err, weighted)
    assert t3.loc[0, "weight"] == 1 and t3.loc[1, "weight"] == 1
    assert t3.loc[2, "weight"] == pytest.approx(max(0.5 / err[2], 0.1)) and t3.loc[2, "weight"] < 1
    np.testing.assert_allclose(weights_from_error(np.array([0.0, 0.25, 5.0, 100.0, np.nan]), weighted),
                               [1, 1, 0.1, 0.1, 1])
    dist = weight_distribution({"segment": t3})
    assert dist.loc[0, "n_used"] == 3 and dist.loc[0, "share_weight_lt_1"] == pytest.approx(1 / 3)


def test_guards_and_closures_exclude_after_reconstruction():
    w = WeeklyForecastConfig(validation_years=[2023])
    seg = recon_rows(n_full_missing_days=[0, 4, 0, 0], n_closed_hours=[0, 0, 5, 0])
    err = np.zeros(4)
    t = adaptive_table(seg, err, w)
    assert t.loc[1, "reason"] == "guard_full_missing_days" and not t.loc[1, "corr_ok"]
    closures = dataclasses.replace(w, reliability=dataclasses.replace(w.reliability, guards=dataclasses.replace(
        w.reliability.guards, exclude_weeks_with_closures=True)))
    assert adaptive_table(seg, err, closures).loc[2, "reason"] == "closure_week"


def test_legacy_policy_is_unchanged_reference():
    w = WeeklyForecastConfig(validation_years=[2023], coverage_policy="legacy", target_series="observed")
    weekly = pd.DataFrame({"approach": "segment", "unit_id": "1", "direction": "PI", "iso_year": 2022,
                           "iso_week": [10, 11], "week_start": pd.to_datetime(["2022-03-07", "2022-03-14"]),
                           "week_end": pd.to_datetime(["2022-03-14", "2022-03-21"]), "is_usable": [True, False],
                           "k_mean_observed": [20.0, 21.0], "k_mean_with_reconstructed": [20.0, 21.5],
                           "temporal_coverage": [0.95, 0.6], "n_cells_reconstructed": [8, 60],
                           "n_cells_expected": [168, 168]})
    t = legacy_table(weekly, w)
    assert t["train_ok"].tolist() == [True, False] and t["weight"].tolist() == [1.0, 1.0]
    assert t["y"].tolist() == [20.0, 21.0] and t["corr_ok"].tolist() == [True, w.coverage.min_pair_coverage <= 0.6]
