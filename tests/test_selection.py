"""Sélection des tronçons : dénominateur, motifs, période de préparation seule, valeurs reconstruites ignorées."""
import numpy as np
import pandas as pd

from periph.config import SelectionConfig
from periph.grid import HourlyGrid, PanelMatrices
from periph.quality.panel import coverage_by_segment
from periph.quality.selection import select_segments
from periph.quality.states import ObsState


def make_panel() -> PanelMatrices:
    grid = HourlyGrid.from_local_dates(pd.Timestamp("2023-01-01").date(), pd.Timestamp("2023-01-11").date(),
                                       "Europe/Paris")
    n = len(grid)
    state = np.full((n, 5), ObsState.VALID, dtype=np.int8)
    state[: n // 2, 1] = ObsState.CLOSED            # 50 % fermé : au dénominateur, pas au numérateur
    state[:, 2] = ObsState.K_MISSING                # lignes présentes, aucune valide
    state[:, 3] = ObsState.ABSENT                   # jamais observé
    state[: int(n * 0.85), 4] = ObsState.VALID      # 85 % valide puis absent
    state[int(n * 0.85):, 4] = ObsState.ABSENT
    k = np.where(state == ObsState.VALID, 20.0, np.nan).astype(np.float32)
    return PanelMatrices(grid=grid, segments=np.array([10, 11, 12, 13, 14]), k=k, state=state)


def segments_info() -> pd.DataFrame:
    return pd.DataFrame({"iu_ac": [10, 11, 12, 13, 14], "direction": ["PI"] * 5})


def test_coverage_denominator_and_reasons():
    panel = make_panel()
    cov = coverage_by_segment(panel, np.ones(len(panel.grid), bool))
    n = len(panel.grid)
    assert (cov["n_hours"] == n).all()
    assert cov.set_index("iu_ac").loc[11, "valid_coverage"] == 0.5
    assert cov.set_index("iu_ac").loc[11, "valid_coverage_open"] == 1.0
    assert cov.set_index("iu_ac").loc[13, "n_present"] == 0
    table = select_segments(cov, segments_info(), SelectionConfig(min_valid_coverage=0.8)).set_index("iu_ac")
    assert table["reason"].to_dict() == {10: "coverage_ok", 11: "coverage_below_threshold",
                                         12: "no_valid_in_fit_period", 13: "never_observed_in_fit_period",
                                         14: "coverage_ok"}
    assert len(table) == 5                          # rien n'est supprimé
    t9 = select_segments(cov, segments_info(), SelectionConfig(min_valid_coverage=0.9)).set_index("iu_ac")
    assert not t9.loc[14, "selected"]               # seuil configurable


def test_selection_uses_only_preparation_rows():
    panel = make_panel()
    prep = np.arange(len(panel.grid)) < len(panel.grid) // 2
    state2 = panel.state.copy()
    state2[~prep] = ObsState.ABSENT                 # tout changer après la période de préparation
    p2 = PanelMatrices(grid=panel.grid, segments=panel.segments, k=panel.k, state=state2)
    a = coverage_by_segment(panel, prep)
    b = coverage_by_segment(p2, prep)
    pd.testing.assert_frame_equal(a, b)
