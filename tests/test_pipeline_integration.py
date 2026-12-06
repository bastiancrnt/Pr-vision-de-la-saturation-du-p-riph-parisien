"""Test de bout en bout sur données synthétiques (quelques mois, 12 tronçons)."""
import pandas as pd
import pytest

from periph.config import load_settings
from periph.modeling.splits import LeakageError
from periph.pipeline.runner import PipelineError, run_pipeline
from periph.run_context import start_run


def test_full_pipeline_on_synthetic_data(project):
    settings, path = project
    ctx = start_run(settings, path, [])
    journal = run_pipeline(ctx, ["all"])
    assert [e["status"] for e in journal] == ["ran"] * len(journal)

    counts = ctx.processed.read_json("quality/ingest_counts.json")
    assert counts["duplicate_identical_keys"] == 1 and counts["duplicate_contradictory_keys"] == 1
    assert counts["excluded_reserved_backtest_period"] > 0

    obs = ctx.processed.read_parquet("observations.parquet")
    assert obs["ts_utc"].max() < pd.Timestamp("2023-05-01", tz="Europe/Paris")

    for scenario in settings.dataset.scenarios:
        ds = ctx.processed.read_parquet(f"datasets/{scenario}.parquet")
        assert ds["target_ts_utc"].max() < pd.Timestamp("2023-05-01", tz="Europe/Paris")
        assert ds["target_is_observed"].all()

    metrics = ctx.outputs.read_csv("cv/metrics_overall.csv")
    assert set(metrics["model"]) == {m.name for m in settings.models if m.enabled}
    assert set(metrics["fold"]) == {"valid_mar", "valid_apr"}
    assert metrics["mae"].notna().all()
    h1 = metrics[(metrics["scenario"] == "h1")].groupby("model")["mae"].mean()
    assert h1["persistence"] < h1["seasonal_weekly"]       # cohérence sur une série autocorrélée
    assert ctx.outputs.exists("report.md")

    # Deuxième exécution : les étapes de préparation sont reprises du cache.
    ctx2 = start_run(settings, path, [])
    journal2 = run_pipeline(ctx2, ["prepare", "datasets"])
    assert {e["status"] for e in journal2} == {"cached"}

    # Changer un seuil de sélection invalide la sélection et l'aval, pas l'ingestion.
    s3 = load_settings(path, ["selection.min_valid_coverage=0.5"])
    journal3 = {e["step"]: e["status"] for e in run_pipeline(start_run(s3, path, []), ["prepare", "datasets"])}
    assert journal3["ingest"] == "cached" and journal3["selection"] == "ran" and journal3["datasets"] == "ran"


def test_single_step_without_dependencies_fails_explicitly(project):
    settings, path = project
    with pytest.raises(PipelineError, match="jamais été exécutée"):
        run_pipeline(start_run(settings, path, []), ["datasets"])


def test_final_backtest_requires_explicit_authorisation(project):
    settings, path = project
    ctx = start_run(settings, path, [])
    with pytest.raises(LeakageError):
        run_pipeline(ctx, ["final_backtest"], with_dependencies=True)
    with pytest.raises(LeakageError):  # drapeau CLI sans autorisation dans la configuration
        run_pipeline(ctx, ["final_backtest"], with_dependencies=True, allow_final_backtest=True)


def test_final_backtest_runs_when_authorised(project):
    _, path = project
    settings = load_settings(path, ["periods.backtest_enabled=true"])
    ctx = start_run(settings, path, [])
    run_pipeline(ctx, ["final_backtest"], with_dependencies=True, allow_final_backtest=True)
    m = ctx.outputs.read_csv("final_backtest/metrics_overall.csv")
    assert set(m["fold"]) == {"final_backtest"} and m["mae"].notna().all()
