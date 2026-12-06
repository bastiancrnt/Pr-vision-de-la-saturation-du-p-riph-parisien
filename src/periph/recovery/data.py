"""Chargement des artefacts de préparation sous forme de matrices (aucune écriture, aucun recalcul).

Réutilise : panel tronçon x heure (`panel.npz`), reconstruction actuelle (`reconstruction/series.npz`),
sélection des 142 tronçons (`segments_selection.parquet`), topologie (`topology/*.parquet`), calendrier
(`calendar/daily.parquet`), index jours / semaines ISO du pipeline (`weekly.aggregation.build_time_index`).

Conventions :
- `k_all` (T, S_all) : observations VALIDES uniquement (NaN sinon), tous les tronçons PI/PE (les tronçons
  non retenus restent des entrées spatiales, D13) ;
- colonnes « cibles » : les tronçons sélectionnés (panel figé, jamais modifié) ;
- `fit_rows` : période de préparation du pipeline (2020-2023), seule période d'ajustement des paramètres.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from periph.artifacts import ArtifactStore
from periph.config import Settings, load_settings
from periph.grid import HourlyGrid
from periph.modeling.splits import assert_development_only, preparation_window
from periph.profiles import weekly_slots
from periph.quality.panel import panel_from_arrays
from periph.quality.states import ObsState
from periph.weekly.aggregation import TimeIndex, build_time_index
from periph.weekly.calendar_weeks import DAY_TYPES, day_attributes, week_table

log = logging.getLogger(__name__)

SEASONS = ["winter", "spring", "summer", "autumn"]


@dataclass
class RecoveryData:
    settings: Settings
    grid: HourlyGrid
    k_all: np.ndarray            # (T, S_all) float64
    closed_all: np.ndarray       # (T, S_all) bool : tronçon barré
    segments_all: np.ndarray
    direction_all: np.ndarray
    position_all: np.ndarray
    tcols: np.ndarray            # colonnes (dans k_all) des tronçons cibles
    k_offline_t: np.ndarray | None   # (T, S_t) observé + reconstruction D12 (étude ; None dans le pipeline)
    tindex: TimeIndex
    days: pd.DataFrame           # une ligne par jour local touché par la grille (attributs codés)
    weeks: pd.DataFrame          # une ligne par semaine ISO touchée par la grille
    fit_rows: np.ndarray         # (T,) bool
    neighbours: pd.DataFrame     # topologie : (iu_ac, neighbour_iu_ac, signed_distance, direction)

    # ------------------------------------------------------------------ dérivés
    @property
    def n_rows(self) -> int:
        return self.k_all.shape[0]

    @cached_property
    def t_segments(self) -> np.ndarray:
        return self.segments_all[self.tcols]

    @cached_property
    def t_direction(self) -> np.ndarray:
        return self.direction_all[self.tcols]

    @cached_property
    def all_to_t(self) -> np.ndarray:
        out = np.full(len(self.segments_all), -1, dtype=np.int64)
        out[self.tcols] = np.arange(len(self.tcols))
        return out

    @cached_property
    def directions(self) -> list[str]:
        return sorted(set(self.t_direction))

    @cached_property
    def ring_all_cols(self) -> dict[str, np.ndarray]:
        """Colonnes de tous les tronçons d'un anneau, dans l'ordre physique."""
        out = {}
        for d in self.directions:
            idx = np.flatnonzero(self.direction_all == d)
            out[d] = idx[np.argsort(self.position_all[idx])]
        return out

    @cached_property
    def ring_t_cols(self) -> dict[str, np.ndarray]:
        """Colonnes cibles (indices dans l'ensemble cible) de chaque anneau."""
        return {d: np.flatnonzero(self.t_direction == d) for d in self.directions}

    @cached_property
    def hour(self) -> np.ndarray:
        return self.grid.hour_local.astype(np.int64)

    @cached_property
    def dow(self) -> np.ndarray:
        return self.grid.dow_local.astype(np.int64)

    @cached_property
    def slots(self) -> np.ndarray:
        return weekly_slots(self.grid).astype(np.int64)

    @property
    def day_of_row(self) -> np.ndarray:
        return self.tindex.day_of_row

    @property
    def week_of_row(self) -> np.ndarray:
        return self.tindex.week_of_row

    @property
    def week_of_day(self) -> np.ndarray:
        return self.tindex.week_of_day

    @cached_property
    def week_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Première ligne et ligne de fin (exclue) de chaque semaine dans la grille."""
        start = self.weeks["first_row"].to_numpy()
        return start, start + self.weeks["n_rows"].to_numpy()

    @cached_property
    def day_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        start = self.days["first_row"].to_numpy()
        return start, start + self.days["n_rows"].to_numpy()

    @cached_property
    def k_t(self) -> np.ndarray:
        """Observations valides des tronçons cibles (vue)."""
        return self.k_all[:, self.tcols]


def load_recovery_data(config_path: Path | None = None) -> RecoveryData:
    """Lit les artefacts de `paths.processed_dir` (étapes prepare et calendar déjà exécutées)."""
    s = load_settings(config_path)
    return recovery_data_from_store(s, ArtifactStore(s.paths.processed_dir))


def recovery_data_from_store(s: Settings, store: ArtifactStore, fit_window: tuple | None = None,
                             with_offline: bool = True) -> RecoveryData:
    """Matrices de l'étude à partir des artefacts du pipeline (lecture seule).

    `fit_window` : (début, fin exclue) des lignes d'ajustement (horodates UTC) ; par défaut la période de
    préparation du pipeline. `with_offline` : lit aussi la reconstruction D12 (`k_offline`, étude uniquement).
    """
    panel = panel_from_arrays(store.read_npz("panel.npz"))
    assert_development_only(panel.grid.times_utc, s, "panel (reconstruction)")
    sel = store.read_parquet("segments_selection.parquet")
    seg = store.read_parquet("topology/segments.parquet")
    nb = store.read_parquet("topology/neighbours.parquet")
    daily = store.read_parquet("calendar/daily.parquet")

    info = seg.set_index("iu_ac").reindex(panel.segments)
    if info["direction"].isna().any():
        raise ValueError("Tronçons du panel absents de la topologie")
    selected = sel.loc[sel["selected"].astype(bool), "iu_ac"].astype(np.int64)
    order = (info.assign(col=np.arange(len(info))).loc[selected.to_numpy()]
             .sort_values(["direction", "position"]))
    tcols = order["col"].to_numpy(np.int64)
    log.info("Tronçons cibles : %d (%s)", len(tcols), order["direction"].value_counts().to_dict())

    k_all = panel.k.astype("float64")
    k_off = None
    if with_offline:
        series = store.read_npz("reconstruction/series.npz")
        k_off = series["k_offline"][:, tcols].astype("float64")
        k_off = np.where(np.isfinite(k_all[:, tcols]), k_all[:, tcols], k_off)

    days_attr = day_attributes(daily, s.time.source_timezone)
    weeks_all = week_table(days_attr)
    tindex = build_time_index(panel.grid, days_attr, weeks_all)
    days = _encode_days(tindex.days)
    weeks = _encode_weeks(tindex.weeks)
    if (weeks.loc[~weeks["truncated"], "iso_year"] >= s.periods.backtest_start.year).any():
        raise ValueError("Semaine complète appartenant à la période réservée : refus (D11)")

    lo, hi = fit_window if fit_window is not None else preparation_window(s)
    t = panel.grid.times_utc
    fit_rows = np.asarray((t >= lo) & (t < hi))
    return RecoveryData(
        settings=s, grid=panel.grid, k_all=k_all, closed_all=panel.state == ObsState.CLOSED,
        segments_all=panel.segments.astype(np.int64), direction_all=info["direction"].astype(str).to_numpy(),
        position_all=info["position"].to_numpy(np.int64), tcols=tcols, k_offline_t=k_off, tindex=tindex,
        days=days, weeks=weeks, fit_rows=fit_rows, neighbours=nb)


def _encode_days(days: pd.DataFrame) -> pd.DataFrame:
    d = days.copy()
    d["day_type_code"] = pd.Categorical(d["day_type"], categories=DAY_TYPES).codes.astype(np.int64)
    d["season_code"] = pd.Categorical(d["season"], categories=SEASONS).codes.astype(np.int64)
    d["vac_code"] = d["is_vacation_day"].astype(np.int64)
    d["vac_cat_code"] = d["vacation_week_category"].cat.codes.astype(np.int64)
    dates = pd.DatetimeIndex(d["date"])
    d["year"] = dates.year
    d["doy"] = dates.day_of_year
    d["truncated"] = d["n_rows"] < d["n_hours"]
    return d


def _encode_weeks(weeks: pd.DataFrame) -> pd.DataFrame:
    w = weeks.copy()
    w["truncated"] = w["n_rows"] < w["n_hours_expected"]
    w["start_year"] = pd.DatetimeIndex(w["week_start"]).year       # convention du pipeline (usable_week_share_by_year)
    w["week_index"] = np.arange(len(w))
    return w
