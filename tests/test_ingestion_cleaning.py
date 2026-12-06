import numpy as np
import pandas as pd

from periph.config import QualityConfig
from periph.ingestion import load_observations, parse_interval_start
from periph.quality.cleaning import classify_observations, deduplicate
from periph.quality.states import ExclusionReason, ObsState
from tests.conftest import PI_IDS


def test_naive_local_timestamps_and_dst():
    s = pd.Series(["2023-03-26 01:00:00", "2023-03-26 02:30:00", "2023-03-26 03:00:00",
                   "2023-10-29 02:00:00", "2023-10-29 04:00:00", "pas une date"]).astype("category")
    ts, masks = parse_interval_start(s, "Europe/Paris", "interval_end", "drop")
    # 01:00 local (CET) = 00:00 UTC, début d'intervalle = 23:00 UTC la veille.
    assert ts.iloc[0] == pd.Timestamp("2023-03-25 23:00", tz="UTC")
    assert masks[ExclusionReason.DST_NONEXISTENT].tolist() == [False, True, False, False, False, False]
    assert masks[ExclusionReason.DST_AMBIGUOUS].tolist() == [False, False, False, True, False, False]
    assert masks[ExclusionReason.UNPARSEABLE_TIMESTAMP].tolist() == [False] * 5 + [True]
    # Deux heures locales consécutives de part et d'autre du passage à l'heure d'été : 1 h réelle d'écart.
    assert ts.iloc[2] - ts.iloc[0] == pd.Timedelta(hours=1)


def test_timestamps_with_offset_are_converted():
    s = pd.Series(["2024-06-01T10:00:00+02:00", "2024-06-01T10:00:00+00:00"])
    ts, _ = parse_interval_start(s, "Europe/Paris", "interval_end", "drop")
    assert ts.iloc[0] == pd.Timestamp("2024-06-01 07:00", tz="UTC")
    assert ts.iloc[1] == pd.Timestamp("2024-06-01 09:00", tz="UTC")


def obs_frame(rows):
    df = pd.DataFrame(rows, columns=["iu_ac", "ts_utc", "k", "q", "etat_barre"])
    df["ts_utc"] = pd.to_datetime(df["ts_utc"], utc=True)
    return df


def test_identical_and_contradictory_duplicates():
    df = obs_frame([(1, "2023-01-01 00:00", 10.0, 500.0, 1), (1, "2023-01-01 00:00", 10.0, 500.0, 1),
                    (1, "2023-01-01 01:00", 10.0, np.nan, 1), (1, "2023-01-01 01:00", 10.0, np.nan, 1),
                    (1, "2023-01-01 02:00", 10.0, 500.0, 1), (1, "2023-01-01 02:00", 11.0, 500.0, 1),
                    (2, "2023-01-01 00:00", 5.0, 100.0, 1)])
    out, excl, counts = deduplicate(df, ["k", "q", "etat_barre"])
    assert counts["duplicate_identical_keys"] == 2          # NaN == NaN pour la comparaison
    assert counts["duplicate_contradictory_keys"] == 1
    assert counts["duplicate_contradictory_rows_removed"] == 2
    assert len(out) == 3
    assert not (out["ts_utc"] == pd.Timestamp("2023-01-01 02:00", tz="UTC")).any()
    assert set(excl["reason"]) == {str(ExclusionReason.DUPLICATE_IDENTICAL), str(ExclusionReason.DUPLICATE_CONTRADICTORY)}


def test_observation_states():
    df = obs_frame([(1, "2023-01-01 00:00", 0.0, 0.0, 1),       # k nul : valide
                    (1, "2023-01-01 01:00", np.nan, 300.0, 1),  # k manquant
                    (1, "2023-01-01 02:00", 20.0, 300.0, 2),    # barré
                    (1, "2023-01-01 03:00", np.nan, np.nan, 3), # invalide
                    (1, "2023-01-01 04:00", 120.0, 300.0, 1),   # hors bornes
                    (1, "2023-01-01 05:00", 15.0, np.nan, 1)])  # valide, q manquant
    out = classify_observations(df, QualityConfig())
    assert out["state"].tolist() == [ObsState.VALID, ObsState.K_MISSING, ObsState.CLOSED, ObsState.INVALID,
                                     ObsState.OUT_OF_RANGE, ObsState.VALID]
    assert out["q_missing"].tolist() == [False, False, False, True, False, True]
    assert out["k"].iloc[1] != 0 and np.isnan(out["k"].iloc[1])  # jamais remplacé par 0


def test_load_excludes_backtest_and_outside_rows(settings):
    res = load_observations(settings)
    lo = pd.Timestamp("2023-01-01", tz="Europe/Paris").tz_convert("UTC")
    hi = pd.Timestamp("2023-05-01", tz="Europe/Paris").tz_convert("UTC")
    assert res.observations["ts_utc"].between(lo, hi, inclusive="left").all()
    assert res.counts["excluded_reserved_backtest_period"] > 0
    assert res.counts["excluded_outside_study_period"] > 0
    assert res.counts["excluded_dst_nonexistent_local_time"] == 1
    assert res.counts["rows_outside_perimeter"] == 0
    # Les lignes réservées ne laissent aucune trace détaillée (seulement un effectif).
    assert str(ExclusionReason.RESERVED_BACKTEST) not in set(res.exclusions["reason"])
    assert set(res.observations["iu_ac"]) >= set(PI_IDS)
