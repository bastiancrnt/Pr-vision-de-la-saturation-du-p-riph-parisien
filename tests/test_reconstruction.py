import numpy as np
import pandas as pd

from periph.config import GapsConfig, ReconstructionConfig, ReconstructionEvaluationConfig
from periph.grid import HourlyGrid, PanelMatrices
from periph.profiles import weekly_slots
from periph.quality.panel import detect_gaps, gap_category_matrix, run_lengths
from periph.quality.states import ObsState, ValueSource
from periph.reconstruction.evaluation import evaluate_reconstruction
from periph.reconstruction.methods import fit_reconstruction, reconstruct
from tests.conftest import synthetic_k

CFG = ReconstructionConfig(
    enabled=True, categories=["short"],
    offline_methods=["neighbour_residual", "residual_interpolation", "profile_context"],
    causal_methods=["neighbour_residual", "profile_context"], neighbour_max_distance=1, min_fit_points=50,
    evaluation=ReconstructionEvaluationConfig(mask_lengths_hours=[1, 3, 12], masks_per_length=60))
GAPS = GapsConfig(short_max_hours=3, medium_max_hours=24)


def setup():
    grid = HourlyGrid.from_local_dates(pd.Timestamp("2023-01-01").date(), pd.Timestamp("2023-03-01").date(),
                                       "Europe/Paris")
    k = synthetic_k(grid.times_utc, 4).astype(np.float32)
    state = np.zeros(k.shape, dtype=np.int8)
    # Tronçon 0 : interruption courte (2 h), longue (30 h), fermeture (3 h).
    for rows, st in ((slice(300, 302), ObsState.ABSENT), (slice(600, 630), ObsState.K_MISSING),
                     (slice(900, 903), ObsState.CLOSED)):
        state[rows, 0] = st
        k[rows, 0] = np.nan
    panel = PanelMatrices(grid=grid, segments=np.array([1, 2, 3, 4]), k=k, state=state)
    nb_cols = [np.array([1, 3]), np.array([0, 2]), np.array([1, 3]), np.array([2, 0])]
    return panel, nb_cols


def test_run_lengths_and_gap_categories():
    starts, ends = run_lengths(np.array([0, 1, 1, 0, 1, 0], bool))
    assert starts.tolist() == [1, 4] and ends.tolist() == [3, 5]
    panel, _ = setup()
    gaps = detect_gaps(panel, GAPS).set_index("start_index")
    assert gaps.loc[300, "category"] == "short" and gaps.loc[300, "n_absent"] == 2
    assert gaps.loc[600, "category"] == "long" and gaps.loc[600, "n_k_missing"] == 30
    assert gaps.loc[900, "category"] == "closure"


def run(panel, nb_cols, fit_rows=None):
    slots = weekly_slots(panel.grid)
    rows = np.ones(len(panel.grid), bool) if fit_rows is None else fit_rows
    model = fit_reconstruction(panel.k, slots, rows, nb_cols, CFG)
    codes = gap_category_matrix(panel, detect_gaps(panel, GAPS))
    return reconstruct(panel.k, panel.state, codes, slots, model, CFG, GAPS, (0, 100)), model, codes


def test_only_short_gaps_are_reconstructed_offline_and_flagged():
    panel, nb_cols = setup()
    res, _, _ = run(panel, nb_cols)
    src = res.source_offline[:, 0]
    assert (src[300:302] > ValueSource.OBSERVED).all()            # courte : reconstruite et marquée
    assert (src[600:630] == ValueSource.MISSING).all()             # longue : non reconstruite
    assert (src[900:903] == ValueSource.MISSING).all()             # fermeture : jamais reconstruite
    assert np.array_equal(res.k_offline[:, 1:], panel.k[:, 1:])    # observations réelles inchangées
    assert (res.source_offline[:, 1:] == ValueSource.OBSERVED).all()


def test_causal_series_uses_no_future_information():
    panel, nb_cols = setup()
    slots = weekly_slots(panel.grid)
    ref, model, codes = run(panel, nb_cols, fit_rows=np.arange(len(panel.grid)) < 250)
    k2 = panel.k.copy()
    k2[301:] += 20                                                 # tout le futur de l'heure 300 change
    alt = reconstruct(k2, panel.state, codes, slots, model, CFG, GAPS, (0, 100))
    assert ref.source_causal[300, 0] > ValueSource.OBSERVED
    assert np.isclose(ref.k_causal[300, 0], alt.k_causal[300, 0])


def test_causal_reconstruction_stops_after_max_age():
    panel, nb_cols = setup()
    res, _, _ = run(panel, nb_cols)
    src = res.source_causal[600:630, 0]
    assert (src[:3] > ValueSource.OBSERVED).all() and (src[3:] == ValueSource.MISSING).all()
    assert (res.source_causal[900:903, 0] == ValueSource.MISSING).all()   # fermeture


def test_masking_evaluation_is_accurate_on_synthetic_data():
    panel, nb_cols = setup()
    table = evaluate_reconstruction(panel.k[:800], weekly_slots(panel.grid)[:800], nb_cols, CFG, (0, 100), seed=1)
    assert set(table["gap_length_h"]) == {1, 3, 12}
    sel = table[table["scope"] == "all_positions"].set_index(["method", "gap_length_h"])["mae"]
    assert (sel["neighbour_residual"] < 2.0).all()                 # composante commune bien captée
    assert sel["neighbour_residual"].mean() < sel["profile_context"].mean()
