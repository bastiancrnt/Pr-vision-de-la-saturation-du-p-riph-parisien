"""Chaîne de désagrégation d'une année cible : niveau hebdomadaire d'une unité -> cellules (heure, tronçon).

    k(heure h, tronçon s) = L(unité, semaine) x c_jour(unité, jour) x p(tronçon, jour) x c_heure(tronçon, h)

- approche `ring` : unité = cercle ; p = part spatiale du tronçon (moyenne 1 sur le cercle) ;
- approche `segment` : unité = tronçon ; p = 1.
Les coefficients sont estimés une fois par année cible, sur les données antérieures à la prévision
initiale, et partagés par les stratégies A, B et C (D20) : les écarts entre stratégies proviennent donc
uniquement de la prévision hebdomadaire. Le produit est linéaire en L : changer la méthode hebdomadaire
ne demande aucun recalcul des profils, et inversement.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd

from periph.disaggregation.daily import daily_coefficients
from periph.disaggregation.hierarchy import HierarchicalTable
from periph.disaggregation.hourly import hourly_coefficients
from periph.disaggregation.reconciliation import clip_preserving_mean, coherence_report
from periph.disaggregation.spatial import spatial_shares
from periph.weekly.aggregation import CellData, TimeIndex


@dataclass
class ShapeModel:
    """Facteurs de forme d'une année cible (indices relatifs aux lignes de l'année)."""

    approach: str
    rows: slice                           # lignes de la grille couvertes (semaines ISO complètes)
    units: list[tuple[str, str]]          # (unit_id, sens)
    unit_of_segment: np.ndarray           # (S,) indice d'unité de chaque tronçon
    directions: np.ndarray                # (S,)
    day_of_row: np.ndarray                # (T_y,)
    week_of_row: np.ndarray               # (T_y,)
    week_of_day: np.ndarray               # (D_y,)
    day_starts: np.ndarray                # (D_y,)
    n_hours: np.ndarray                   # (D_y,)
    daily: np.ndarray                     # (D_y, U)
    spatial: np.ndarray                   # (D_y, S)
    hourly: np.ndarray                    # (T_y, S)
    levels_used: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_weeks(self) -> int:
        return int(self.week_of_day.max()) + 1

    @cached_property
    def day_shape(self) -> np.ndarray:
        """(D_y, S) : prévision journalière du tronçon pour un niveau hebdomadaire de 1."""
        return self.daily[:, self.unit_of_segment] * self.spatial

    @cached_property
    def cell_shape(self) -> np.ndarray:
        """(T_y, S) : prévision horaire pour un niveau hebdomadaire de 1."""
        return self.day_shape[self.day_of_row] * self.hourly

    def segment_daily(self, levels: np.ndarray) -> np.ndarray:
        """Prévision journalière (D_y, S) à partir des niveaux hebdomadaires (U, W)."""
        return levels[self.unit_of_segment][:, self.week_of_day].T * self.day_shape

    def ring_daily(self, levels: np.ndarray) -> np.ndarray | None:
        """Prévision journalière des cercles (D_y, U) : seulement pour l'approche ring."""
        return levels[:, self.week_of_day].T * self.daily if self.approach == "ring" else None

    def cells(self, levels: np.ndarray, bounds: tuple[float, float] | None) -> tuple[np.ndarray, np.ndarray]:
        """Prévision horaire (T_y, S) et masque des jours dont la moyenne sort des bornes."""
        values = levels[self.unit_of_segment][:, self.week_of_row].T * self.cell_shape
        if bounds is None:
            return values, np.zeros((len(self.day_starts), values.shape[1]), bool)
        return clip_preserving_mean(values, self.day_starts, *bounds)

    def matched_factor(self, valid: np.ndarray) -> np.ndarray:
        """(U, W) : moyenne de la forme sur les cellules valides de chaque unité et semaine.

        Prévision comparable au réel observé = L x facteur (mêmes tronçons, mêmes heures valides).
        """
        week_starts = np.flatnonzero(np.r_[True, self.week_of_row[1:] != self.week_of_row[:-1]])
        s = np.add.reduceat(np.where(valid, self.cell_shape, 0.0), week_starts, axis=0)
        n = np.add.reduceat(valid.astype("float64"), week_starts, axis=0)
        out = np.full((len(self.units), len(week_starts)), np.nan)
        for u in range(len(self.units)):
            cols = self.unit_of_segment == u
            with np.errstate(invalid="ignore", divide="ignore"):
                out[u] = s[:, cols].sum(axis=1) / n[:, cols].sum(axis=1)
        return out

    def coherence(self, levels: np.ndarray, bounds: tuple[float, float] | None) -> pd.DataFrame:
        cells, infeasible = self.cells(levels, bounds)
        lo_hi = bounds or (-np.inf, np.inf)
        return coherence_report(cells, self.segment_daily(levels), levels, self.day_starts, self.week_of_day,
                                self.n_hours, self.unit_of_segment, self.ring_daily(levels), self.directions,
                                infeasible, lo_hi)


def year_rows(tindex: TimeIndex, iso_year: int) -> slice:
    """Lignes de la grille des semaines ISO de l'année (erreur si une semaine est incomplète)."""
    w = tindex.weeks
    sel = w.index[w["iso_year"] == iso_year]
    if not len(sel) or (w.loc[sel, "n_rows"] != w.loc[sel, "n_hours_expected"]).any():
        raise ValueError(f"Année ISO {iso_year} : semaines absentes ou incomplètes dans la grille")
    first = int(w.loc[sel[0], "first_row"])
    last = int(w.loc[sel[-1], "first_row"] + w.loc[sel[-1], "n_rows"])
    return slice(first, last)


def build_shape(approach: str, cells: CellData, tindex: TimeIndex, rows: slice, daily_table: HierarchicalTable,
                hourly_table: HierarchicalTable, spatial_table: HierarchicalTable | None) -> ShapeModel:
    """Assemble les facteurs de forme d'une année cible."""
    units_full = cells.unit_columns(approach)
    units = [(u, d) for u, d, _ in units_full]
    unit_of_segment = np.empty(len(cells.segments), dtype=np.int64)
    for i, (_, _, cols) in enumerate(units_full):
        unit_of_segment[cols] = i
    row_day = tindex.day_of_row[rows]
    d0, d1 = row_day[0], row_day[-1] + 1
    days = tindex.days.iloc[d0:d1].reset_index(drop=True)
    daily, lvl_daily = daily_coefficients(daily_table, units, days, approach)
    if approach == "ring":
        if spatial_table is None:
            raise ValueError("Approche ring : parts spatiales requises")
        spatial, lvl_spatial = spatial_shares(spatial_table, cells.segments, cells.directions, days)
    else:
        spatial, lvl_spatial = np.ones((len(days), len(cells.segments))), None
    hourly, lvl_hourly = hourly_coefficients(hourly_table, cells, tindex, rows)
    week_of_day = tindex.week_of_day[d0:d1] - tindex.week_of_day[d0]
    levels_used = {"daily": lvl_daily, "hourly": lvl_hourly}
    if lvl_spatial is not None:
        levels_used["spatial"] = lvl_spatial
    return ShapeModel(approach, rows, units, unit_of_segment, cells.directions, row_day - d0,
                      tindex.week_of_row[rows] - tindex.week_of_row[rows.start], week_of_day,
                      days["first_row"].to_numpy() - rows.start, days["n_hours"].to_numpy(), daily, spatial,
                      hourly, levels_used)
