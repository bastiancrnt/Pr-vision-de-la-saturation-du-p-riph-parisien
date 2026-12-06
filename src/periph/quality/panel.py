"""Panel complet (tronçon x heure), interruptions et couverture.

Le panel distingue explicitement : heure absente (aucune ligne), ligne présente avec k vide, tronçon
barré, observation invalide ou hors bornes, observation valide. Les interruptions sont les suites
maximales d'heures non valides d'un tronçon ; elles sont classées par durée (paramètres `gaps`).
Une interruption contenant une fermeture est classée `closure` et n'est jamais reconstruite.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.config import GapsConfig
from periph.grid import HourlyGrid, PanelMatrices
from periph.quality.states import ObsState
from periph.validation import DataValidationError, require_columns

GAP_CATEGORIES = ("short", "medium", "long", "closure")


def build_panel(obs: pd.DataFrame, segments: np.ndarray, grid: HourlyGrid) -> PanelMatrices:
    """Place les observations sur la grille ; les cellules sans ligne sont ABSENT."""
    require_columns(obs, ["iu_ac", "ts_utc", "k", "q", "state"], "observations")
    col_of = {int(s): i for i, s in enumerate(segments)}
    cols = obs["iu_ac"].map(col_of).to_numpy(dtype="float64", na_value=np.nan)
    rows = grid.positions(obs["ts_utc"])
    ok = ~np.isnan(cols) & (rows >= 0)
    r, c = rows[ok], cols[ok].astype(np.int64)
    shape = (len(grid), len(segments))
    flat = r * shape[1] + c
    if len(np.unique(flat)) != len(flat):
        raise DataValidationError("Panel : plusieurs observations pour une même cellule (dédupliquer avant)")
    state = np.full(shape, ObsState.ABSENT, dtype=np.int8)
    k = np.full(shape, np.nan, dtype=np.float32)
    q = np.full(shape, np.nan, dtype=np.float32)
    st = obs["state"].to_numpy()[ok]
    state[r, c] = st
    valid = st == ObsState.VALID
    k[r[valid], c[valid]] = obs["k"].to_numpy(dtype="float64")[ok][valid]
    q[r, c] = obs["q"].to_numpy(dtype="float64", na_value=np.nan)[ok]
    return PanelMatrices(grid=grid, segments=np.asarray(segments, dtype=np.int64), k=k, state=state, q=q)


def panel_to_long(panel: PanelMatrices) -> pd.DataFrame:
    """Format long (une ligne par cellule) pour la sauvegarde et l'inspection."""
    t_len, s_len = panel.k.shape
    out = pd.DataFrame({
        "iu_ac": np.tile(panel.segments, t_len).astype(np.int32),
        "ts_utc": np.repeat(panel.grid.times_utc.to_numpy(), s_len),
        "k": panel.k.ravel(),
        "state": panel.state.ravel(),
    })
    if panel.q is not None:
        out["q"] = panel.q.ravel()
    for name, mat in panel.extra.items():
        out[name] = mat.ravel()
    out["ts_utc"] = pd.to_datetime(out["ts_utc"], utc=True)
    return out


def panel_to_arrays(panel: PanelMatrices) -> dict[str, np.ndarray]:
    """Représentation sérialisable (npz) : matrices, colonnes et définition de la grille."""
    out = {"k": panel.k, "state": panel.state, "segments": panel.segments,
           "grid": np.array([panel.grid.start_utc.isoformat(), panel.grid.end_utc.isoformat(), panel.grid.timezone])}
    if panel.q is not None:
        out["q"] = panel.q
    return out


def panel_from_arrays(arrays: dict[str, np.ndarray]) -> PanelMatrices:
    """Inverse de `panel_to_arrays`."""
    start, end, tz = (str(x) for x in arrays["grid"])
    grid = HourlyGrid(pd.Timestamp(start), pd.Timestamp(end), tz)
    return PanelMatrices(grid=grid, segments=arrays["segments"].astype(np.int64), k=arrays["k"],
                         state=arrays["state"], q=arrays.get("q"))


def run_lengths(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Débuts et fins (exclues) des suites de True d'un vecteur booléen."""
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    diff = np.diff(padded)
    return np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)


def detect_gaps(panel: PanelMatrices, cfg: GapsConfig) -> pd.DataFrame:
    """Une ligne par interruption : bornes, durée, composition par état et catégorie."""
    frames = []
    times = panel.grid.times_utc
    n_t = len(times)
    for j, seg in enumerate(panel.segments):
        st = panel.state[:, j]
        starts, ends = run_lengths(st != ObsState.VALID)
        if not len(starts):
            continue
        cum = {s: np.concatenate(([0], np.cumsum(st == s))) for s in ObsState if s != ObsState.VALID}
        frame = pd.DataFrame({"iu_ac": int(seg), "start_index": starts, "end_index": ends,
                              "length_h": ends - starts})
        for s, c in cum.items():
            frame[f"n_{s.name.lower()}"] = c[ends] - c[starts]
        frame["touches_start"] = starts == 0
        frame["touches_end"] = ends == n_t
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["iu_ac", "start_index", "end_index", "length_h", "category"])
    gaps = pd.concat(frames, ignore_index=True)
    gaps["category"] = classify_gap_lengths(gaps["length_h"].to_numpy(), gaps["n_closed"].to_numpy() > 0, cfg)
    gaps["start_utc"] = times[gaps["start_index"].to_numpy()]
    gaps["end_utc"] = times[np.minimum(gaps["end_index"].to_numpy(), n_t - 1)] + pd.Timedelta(hours=1)
    return gaps


def classify_gap_lengths(length_h: np.ndarray, has_closure: np.ndarray, cfg: GapsConfig) -> np.ndarray:
    """Catégorie d'interruption selon sa durée ; `closure` prioritaire."""
    cat = np.where(length_h <= cfg.short_max_hours, "short",
                   np.where(length_h <= cfg.medium_max_hours, "medium", "long"))
    return np.where(has_closure, "closure", cat).astype(object)


def gap_category_matrix(panel: PanelMatrices, gaps: pd.DataFrame) -> np.ndarray:
    """Matrice (T, S) du code de catégorie d'interruption (-1 si observation valide)."""
    code = {c: i for i, c in enumerate(GAP_CATEGORIES)}
    out = np.full(panel.k.shape, -1, dtype=np.int8)
    col_of = panel.column_of
    for g in gaps.itertuples(index=False):
        out[g.start_index:g.end_index, col_of[int(g.iu_ac)]] = code[g.category]
    return out


def coverage_by_segment(panel: PanelMatrices, row_mask: np.ndarray) -> pd.DataFrame:
    """Couverture de chaque tronçon sur les lignes sélectionnées, avec répartition des états.

    - `n_hours` : heures théoriquement attendues (toutes les heures de la grille sur la période) ;
    - `n_present` : heures avec une ligne source (`n_hours - n_absent`) ;
    - `n_<état>` : répartition par état (valide, k manquant, barré, invalide, hors bornes, absent) ;
    - `valid_coverage = n_valid / n_hours` : dénominateur = heures attendues, fermetures comprises ;
    - `valid_coverage_open = n_valid / (n_hours - n_closed)` : informatif, fermetures exclues.
    Calculé sur le panel brut : les valeurs reconstruites ne sont jamais comptées comme valides.
    """
    st = panel.state[row_mask]
    n = st.shape[0]
    out = pd.DataFrame({"iu_ac": panel.segments, "n_hours": n})
    for s in ObsState:
        out[f"n_{s.name.lower()}"] = (st == s).sum(axis=0)
    out["n_present"] = n - out["n_absent"]
    out["valid_coverage"] = out["n_valid"] / max(n, 1)
    open_hours = (n - out["n_closed"]).clip(lower=1)
    out["valid_coverage_open"] = out["n_valid"] / open_hours
    return out


def gap_summary(gaps: pd.DataFrame) -> pd.DataFrame:
    """Nombre d'interruptions et d'heures concernées par catégorie."""
    if gaps.empty:
        return pd.DataFrame(columns=["category", "n_gaps", "n_hours"])
    return (gaps.groupby("category").agg(n_gaps=("length_h", "size"), n_hours=("length_h", "sum"),
                                         median_length_h=("length_h", "median"))
            .reindex(GAP_CATEGORIES).fillna(0).reset_index())
