import numpy as np
import pandas as pd

from periph.features.spatial import neighbour_values, ring_statistics
from periph.features.temporal import change, hours_since_valid, lag_rows, rolling_stat, seasonal_offset
from periph.topology import build_topology, neighbour_column_at
from tests.conftest import PI_IDS, make_arcs


def test_lag_rows_shifts_into_the_past():
    x = np.arange(6, dtype=np.float32).reshape(-1, 1)
    assert np.isnan(lag_rows(x, 2)[:2]).all()
    assert lag_rows(x, 2)[2:, 0].tolist() == [0, 1, 2, 3]


def test_rolling_window_ends_at_anchor_and_ignores_future():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 3)).astype(np.float32)
    for stat in ("mean", "std", "median", "max"):
        ref = rolling_stat(x, 5, stat)
        y = x.copy()
        y[30:] += 100                     # modification du futur à partir de la ligne 30
        assert np.allclose(rolling_stat(y, 5, stat)[:30], ref[:30], equal_nan=True)
    m = rolling_stat(x, 3, "mean")
    assert np.isclose(m[10, 0], x[8:11, 0].mean())


def test_rolling_requires_enough_values_and_skips_missing():
    x = np.array([[1.0], [np.nan], [np.nan], [np.nan], [5.0]], dtype=np.float32)
    m = rolling_stat(x, 4, "mean", min_fraction=0.5)
    assert np.isnan(m[3, 0])               # 1 valeur sur 4 : insuffisant
    x2 = np.array([[1.0], [np.nan], [3.0], [5.0]], dtype=np.float32)
    assert np.isclose(rolling_stat(x2, 4, "mean")[3, 0], 3.0)


def test_change_and_hours_since_valid():
    x = np.array([[1.0], [3.0], [np.nan], [np.nan], [10.0]], dtype=np.float32)
    assert change(x, 1)[1, 0] == 2.0
    assert hours_since_valid(np.isfinite(x))[:, 0].tolist() == [0, 0, 1, 2, 0]


def test_seasonal_offset_never_exceeds_anchor():
    h = np.array([1, 23, 24, 25, 47, 48, 49])
    m = seasonal_offset(h, 24)
    assert m.tolist() == [24, 24, 24, 48, 48, 48, 72]
    assert np.all(m >= h)                  # t - m <= t - h = ancre


def test_neighbour_values_follow_topology():
    topo = build_topology(make_arcs(), {"PI": "PI_", "PE": "PE_"}, True)
    nb = topo.neighbours(2)
    segments = np.array(PI_IDS)
    x = np.arange(len(segments), dtype=np.float32)[None, :].repeat(2, axis=0)  # valeur = position
    down = neighbour_values(x, neighbour_column_at(segments, nb, 1))
    up = neighbour_values(x, neighbour_column_at(segments, nb, -1))
    assert down[0].tolist() == [1, 2, 3, 4, 5, 0]
    assert up[0].tolist() == [5, 0, 1, 2, 3, 4]


def test_ring_statistics_do_not_mix_directions():
    x = np.array([[10.0, 40.0, 100.0, 100.0]], dtype=np.float32)
    mean, share = ring_statistics(x, np.array([0, 0, 1, 1]), threshold=30)
    assert mean[0].tolist() == [25, 25, 100, 100]
    assert share[0].tolist() == [0.5, 0.5, 1, 1]
