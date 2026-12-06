import pytest
import yaml

from periph.config import ConfigError, load_settings
from tests.conftest import build_test_config


def write(tmp_path, cfg):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return p


def test_default_config_is_valid():
    s = load_settings()
    assert s.periods.backtest_enabled is False
    assert s.periods.backtest_start.year == 2026
    assert all(f.valid_end <= s.periods.development_end for f in s.splits.folds)


def test_unknown_key_is_rejected(tmp_path):
    cfg = build_test_config(tmp_path)
    cfg["selection"]["min_valid_coverag"] = 0.5
    with pytest.raises(ConfigError, match="clés inconnues"):
        load_settings(write(tmp_path, cfg))


def test_override_changes_value(tmp_path):
    s = load_settings(write(tmp_path, build_test_config(tmp_path)), ["selection.min_valid_coverage=0.5"])
    assert s.selection.min_valid_coverage == 0.5


def test_fold_inside_backtest_period_is_rejected(tmp_path):
    cfg = build_test_config(tmp_path)
    cfg["splits"]["folds"][1]["valid_end"] = "2023-05-15"
    with pytest.raises(ConfigError, match="backtest"):
        load_settings(write(tmp_path, cfg))


def test_provisional_methodological_parameters_are_configured():
    """Valeurs provisoires de DECISIONS.md D12-D15 présentes dans la configuration par défaut."""
    s = load_settings()
    assert s.reconstruction.max_gap_hours == 24
    assert s.selection.min_valid_coverage == 0.80
    assert s.spatial.max_neighbour_distance == 4
    assert {sc.name for sc in s.scenarios} >= {"h1", "h3", "h24", "day_ahead"}
    assert s.scenario("h24").kind == "rolling" and s.scenario("day_ahead").kind == "daily"
    assert s.training.start_date is None


def test_training_experiment_shares_preparation_with_default():
    from periph.config import PROJECT_ROOT
    from periph.pipeline.steps import STEPS
    base = load_settings()
    exp = load_settings(PROJECT_ROOT / "configs" / "experiments" / "train_from_2022.yaml")
    assert exp.training.start_date.year == 2022
    for step in STEPS.values():
        if step.cacheable:
            assert base.section_fingerprint(*step.sections) == exp.section_fingerprint(*step.sections), step.name


def test_training_start_after_fold_end_is_rejected(tmp_path):
    cfg = build_test_config(tmp_path)
    cfg["training"] = {"start_date": "2023-03-15"}
    with pytest.raises(ConfigError, match="training.start_date"):
        load_settings(write(tmp_path, cfg))
