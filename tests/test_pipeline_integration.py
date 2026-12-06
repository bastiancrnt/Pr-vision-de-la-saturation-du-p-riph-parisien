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
    journal = run_pipeline(ctx, ["all", "hourly"])   # scénarios horaires isolés dans le groupe `hourly` (D18)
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

    # Seuil de reconstruction : rejoue la reconstruction et les datasets, pas la sélection ni le panel.
    run_pipeline(start_run(settings, path, []), ["prepare", "datasets"])       # retour à l'état de référence
    s4 = load_settings(path, ["reconstruction.max_gap_hours=6"])
    j4 = {e["step"]: e["status"] for e in run_pipeline(start_run(s4, path, []), ["prepare", "datasets"])}
    assert j4["panel"] == "cached" and j4["selection"] == "cached" and j4["spatial_analysis"] == "cached"
    assert j4["reconstruction"] == "ran" and j4["datasets"] == "ran"

    # Plancher d'entraînement (comparaison 2020-2021) : aucune étape de préparation ni dataset rejoué.
    run_pipeline(start_run(settings, path, []), ["prepare", "datasets"])
    s5 = load_settings(path, ["training.start_date=2023-02-01"])
    j5 = run_pipeline(start_run(s5, path, []), ["prepare", "datasets"])
    assert {e["status"] for e in j5} == {"cached"}

    # Liste explicite de tronçons : modifier le CONTENU du fichier invalide la sélection.
    seg_file = path.parent / "segments.csv"
    ids = ctx.processed.read_parquet("segments_selection.parquet")["iu_ac"].tolist()
    pd.DataFrame({"iu_ac": ids[:6]}).to_csv(seg_file, index=False)
    s6 = load_settings(path, [f"selection.segments_file={seg_file.as_posix()}"])
    assert {e["step"]: e["status"] for e in run_pipeline(start_run(s6, path, []), ["selection"])}["selection"] == "ran"
    assert run_pipeline(start_run(s6, path, []), ["selection"])[0]["status"] == "cached"
    pd.DataFrame({"iu_ac": ids[:4]}).to_csv(seg_file, index=False)
    assert run_pipeline(start_run(s6, path, []), ["selection"])[0]["status"] == "ran"
    assert ctx.processed.read_parquet("segments_selection.parquet")["selected"].sum() == 4


def test_training_start_floor_keeps_evaluation_rows(project):
    """Entraînement sans le début d'historique : mêmes lignes évaluées, entraînement plus court."""
    settings, path = project
    ctx = start_run(settings, path, [])
    run_pipeline(ctx, ["prepare", "datasets", "train_evaluate"])
    s2 = load_settings(path, ["training.start_date=2023-02-01"])
    ctx2 = start_run(s2, path, [])
    run_pipeline(ctx2, ["prepare", "datasets", "train_evaluate"])
    for scenario in settings.dataset.scenarios:
        a = ctx.outputs.read_parquet(f"cv/predictions/{scenario}.parquet")
        b = ctx2.outputs.read_parquet(f"cv/predictions/{scenario}.parquet")
        key = ["fold", "model", "iu_ac", "target_ts_utc"]
        pd.testing.assert_frame_equal(a[key + ["y_true"]].reset_index(drop=True),
                                      b[key + ["y_true"]].reset_index(drop=True), check_categorical=False)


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
