import numpy as np
import pandas as pd

from periph.config import ModelSpec
from periph.evaluation.backtesting import mark_common_set
from periph.evaluation.metrics import congestion_class, regression_metrics
from periph.models import create_model


def test_regression_metrics():
    m = regression_metrics(np.array([1.0, 2.0, 3.0, np.nan]), np.array([2.0, 2.0, 2.0, 5.0]))
    assert m["n"] == 3
    assert np.isclose(m["mae"], 2 / 3) and np.isclose(m["bias"], 0.0)
    assert np.isclose(m["rmse"], np.sqrt(2 / 3))


def test_congestion_classes_follow_d4():
    c = congestion_class(np.array([0, 14.9, 15, 30, 50, 100]), [0, 15, 30, 50, 100],
                         ["fluide", "pre_sature", "sature", "bloque"])
    assert list(c) == ["fluide", "fluide", "pre_sature", "sature", "bloque", "bloque"]


def frame(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    f = pd.DataFrame({"iu_ac": rng.integers(1, 4, n), "dow_local": rng.integers(0, 7, n),
                      "hour_local": rng.integers(0, 24, n), "x1": rng.normal(size=n), "x2": rng.normal(size=n),
                      "direction": pd.Categorical(rng.choice(["PI", "PE"], n))})
    f["k_lag_a0"] = f["x1"]
    f["target_k"] = 10 + 2 * f["x1"] - 3 * f["x2"] + rng.normal(0, 0.1, n)
    f.loc[::50, "x2"] = np.nan
    return f


def test_persistence_and_ridge():
    f = frame()
    pers = create_model(ModelSpec("p", "persistence")).fit(f, [], "target_k")
    assert np.array_equal(pers.predict(f), f["k_lag_a0"].to_numpy())
    ridge = create_model(ModelSpec("r", "ridge", params={"alpha": 1e-3}), seed=1).fit(f, ["x1", "x2"], "target_k")
    ok = f["x2"].notna()
    assert np.abs(ridge.predict(f)[ok] - f.loc[ok, "target_k"]).mean() < 0.2
    grouped = create_model(ModelSpec("g", "ridge", grouping="direction")).fit(f, ["x1", "x2"], "target_k")
    assert np.isfinite(grouped.predict(f)).all()


def test_historical_profile_uses_training_rows_only():
    train = pd.DataFrame({"iu_ac": [1, 1], "dow_local": [0, 0], "hour_local": [8, 8], "target_k": [10.0, 20.0]})
    test = pd.DataFrame({"iu_ac": [1, 1, 9], "dow_local": [0, 3, 0], "hour_local": [8, 8, 8],
                         "target_k": [1000.0, 1000.0, 1000.0]})
    m = create_model(ModelSpec("h", "historical_profile")).fit(train, [], "target_k")
    assert m.predict(test).tolist() == [15.0, 15.0, 15.0]   # repli tronçon x heure puis global


def test_common_set_requires_all_models():
    pred = pd.DataFrame({"scenario": "h1", "fold": "f", "iu_ac": [1, 1, 2, 2],
                         "target_ts_utc": pd.to_datetime(["2023-01-01"] * 4, utc=True),
                         "model": ["a", "b", "a", "b"], "y_pred": [1.0, 2.0, np.nan, 3.0], "y_true": 1.0})
    assert mark_common_set(pred)["in_common_set"].tolist() == [True, True, False, False]
