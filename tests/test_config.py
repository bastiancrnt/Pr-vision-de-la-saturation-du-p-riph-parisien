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
