"""Agrégations journalières et hebdomadaires du taux d'occupation, par tronçon ou par cercle (D19).

`k` est un taux : il n'est jamais sommé entre périodes ou tronçons, seulement moyenné. Définitions
(pondérations documentées dans DECISIONS.md, D20) :

- moyenne d'une unité sur une période = moyenne arithmétique de k sur les cellules (tronçon, heure)
  valides de la période ; pour un cercle, chaque tronçon sélectionné et chaque heure pèsent autant ;
- `k_mean_observed` : observations réelles uniquement ; `k_mean_with_reconstructed` : observations +
  valeurs reconstruites hors ligne (D12). Les reconstructions ne servent jamais de vérité terrain ;
- couvertures calculées directement à chaque maille (D9, aucune propagation jour -> semaine) :
  `cell_coverage` = cellules observées / cellules attendues ;
  `temporal_coverage` = heures valides de l'unité / heures attendues (cercle : heure où la part de
  tronçons observés >= `min_spatial_coverage`) ;
  `spatial_coverage` = part des tronçons de l'unité dont la couverture temporelle sur la période atteint
  le seuil de la maille.
- heures attendues = heures locales réelles (167, 168 ou 169 par semaine), y compris hors de la grille :
  une semaine coupée par le bord de la période est simplement peu couverte.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from periph.grid import HourlyGrid

UNIT_COLUMNS = ["approach", "unit_id", "direction"]


@dataclass
class CellData:
    """Cellules (heure x tronçon sélectionné) d'une grille, observées et reconstruites."""

    grid: HourlyGrid
    segments: np.ndarray            # iu_ac des colonnes
    directions: np.ndarray          # sens de chaque colonne (PI, PE)
    k_obs: np.ndarray               # (T, S) observations valides, NaN sinon
    k_rec: np.ndarray               # (T, S) observations + reconstructions hors ligne, NaN sinon

    def __post_init__(self) -> None:
        shape = (len(self.grid), len(self.segments))
        if self.k_obs.shape != shape or self.k_rec.shape != shape:
            raise ValueError(f"CellData : matrices de forme {self.k_obs.shape} / {self.k_rec.shape}, attendu {shape}")

    def ring_columns(self) -> dict[str, np.ndarray]:
        return {d: np.flatnonzero(self.directions == d) for d in sorted(set(self.directions))}

    def unit_columns(self, approach: str) -> list[tuple[str, str, np.ndarray]]:
        """(unit_id, sens, colonnes) des unités d'une approche spatiale."""
        if approach == "ring":
            return [(d, d, cols) for d, cols in self.ring_columns().items()]
        return [(str(int(s)), str(self.directions[j]), np.array([j])) for j, s in enumerate(self.segments)]


@dataclass
class TimeIndex:
    """Correspondance lignes de grille -> jours locaux -> semaines ISO (blocs contigus)."""

    days: pd.DataFrame              # attributs journaliers + first_row, n_rows
    weeks: pd.DataFrame             # table des semaines + first_row, n_rows
    day_of_row: np.ndarray
    week_of_row: np.ndarray
    week_of_day: np.ndarray

    @property
    def day_starts(self) -> np.ndarray:
        return self.days["first_row"].to_numpy()

    @property
    def week_starts(self) -> np.ndarray:
        return self.weeks["first_row"].to_numpy()


def build_time_index(grid: HourlyGrid, day_attrs: pd.DataFrame, week_table: pd.DataFrame) -> TimeIndex:
    """Index des jours et semaines touchés par la grille ; erreur si le calendrier ne les couvre pas."""
    dates = pd.DatetimeIndex(grid.date_local)
    n = len(dates)
    starts = np.flatnonzero(np.r_[True, dates[1:] != dates[:-1]])
    days = day_attrs.set_index("date").reindex(dates[starts])
    if days["n_hours"].isna().any():
        raise ValueError("Calendrier journalier incomplet pour la grille")
    days = days.rename_axis("date").reset_index()
    days["first_row"] = starts
    days["n_rows"] = np.diff(np.r_[starts, n])
    wk_change = np.flatnonzero(np.r_[True, days["week_start"].to_numpy()[1:] != days["week_start"].to_numpy()[:-1]])
    weeks = week_table.set_index("week_start").reindex(days["week_start"].to_numpy()[wk_change])
    if weeks["iso_year"].isna().any():
        raise ValueError("Table des semaines incomplète pour la grille")
    weeks = weeks.rename_axis("week_start").reset_index()
    weeks["first_row"] = starts[wk_change]
    weeks["n_rows"] = np.diff(np.r_[weeks["first_row"].to_numpy(), n])
    week_of_day = np.repeat(np.arange(len(wk_change)), np.diff(np.r_[wk_change, len(days)]))
    day_of_row = np.repeat(np.arange(len(days)), days["n_rows"].to_numpy())
    return TimeIndex(days, weeks, day_of_row, week_of_day[day_of_row], week_of_day)


def block_sums(values: np.ndarray, valid: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sommes et effectifs des valeurs valides par blocs de lignes contigus (axe 0)."""
    v = np.where(valid, values, 0.0).astype("float64")
    return np.add.reduceat(v, starts, axis=0), np.add.reduceat(valid.astype(np.int32), starts, axis=0)


def unit_period_table(cells: CellData, starts: np.ndarray, n_hours_expected: np.ndarray, keys: pd.DataFrame,
                      approach: str, min_spatial_coverage: float, min_period_coverage: float) -> pd.DataFrame:
    """Une ligne par (période, unité) : moyennes, effectifs et couvertures (voir docstring du module)."""
    obs = np.isfinite(cells.k_obs)
    rec = np.isfinite(cells.k_rec)
    s_obs, n_obs = block_sums(cells.k_obs, obs, starts)
    s_rec, n_rec = block_sums(cells.k_rec, rec, starts)
    expected = np.asarray(n_hours_expected, dtype="float64")
    seg_cov = n_obs / expected[:, None]
    frames = []
    for unit_id, direction, cols in cells.unit_columns(approach):
        if approach == "ring":
            share = obs[:, cols].mean(axis=1)
            hours_ok = np.add.reduceat((share >= min_spatial_coverage).astype(np.int32), starts)
        else:
            hours_ok = n_obs[:, cols[0]]
        so, no = s_obs[:, cols].sum(axis=1), n_obs[:, cols].sum(axis=1)
        sr, nr = s_rec[:, cols].sum(axis=1), n_rec[:, cols].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            frame = keys.copy()
            frame["approach"] = approach
            frame["unit_id"] = unit_id
            frame["direction"] = direction
            frame["n_segments"] = len(cols)
            frame["k_mean_observed"] = np.where(no > 0, so / no, np.nan)
            frame["k_mean_with_reconstructed"] = np.where(nr > 0, sr / nr, np.nan)
            frame["n_hours_expected"] = expected.astype(np.int32)
            frame["n_cells_expected"] = (expected * len(cols)).astype(np.int64)
            frame["n_cells_observed"] = no
            frame["n_cells_reconstructed"] = nr - no
            frame["cell_coverage"] = no / (expected * len(cols))
            frame["temporal_coverage"] = hours_ok / expected
            frame["spatial_coverage"] = (seg_cov[:, cols] >= min_period_coverage).mean(axis=1)
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    out["is_usable"] = out["temporal_coverage"] >= min_period_coverage
    return out


def weekly_unit_table(cells: CellData, tindex: TimeIndex, approach: str, min_spatial_coverage: float,
                      min_week_coverage: float) -> pd.DataFrame:
    """Agrégation hebdomadaire (semaines ISO) d'une approche spatiale."""
    keys = tindex.weeks[["iso_year", "iso_week", "week_start", "week_end"]].reset_index(drop=True)
    return unit_period_table(cells, tindex.week_starts, tindex.weeks["n_hours_expected"].to_numpy(), keys,
                             approach, min_spatial_coverage, min_week_coverage)


def daily_unit_table(cells: CellData, tindex: TimeIndex, approach: str, min_spatial_coverage: float,
                     min_day_coverage: float) -> pd.DataFrame:
    """Agrégation journalière (dates locales) d'une approche spatiale."""
    keys = tindex.days[["date", "week_start", "iso_year", "iso_week"]].reset_index(drop=True)
    return unit_period_table(cells, tindex.day_starts, tindex.days["n_hours"].to_numpy(), keys,
                             approach, min_spatial_coverage, min_day_coverage)
