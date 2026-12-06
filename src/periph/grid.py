"""Grille horaire régulière et représentation matricielle (temps x tronçon) du panel.

Tous les calculs temporels (retards, fenêtres, horizons) se font sur une grille UTC régulière : un
décalage d'une ligne vaut toujours une heure réelle, y compris aux changements d'heure. Les attributs
calendaires (heure, jour, date) sont, eux, lus en heure locale.

Convention : un instant de la grille est le DÉBUT de l'heure mesurée.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd

HOUR = pd.Timedelta(hours=1)


def local_date_to_utc(day: dt.date, timezone: str) -> pd.Timestamp:
    """Minuit local d'une date, exprimé en UTC."""
    return pd.Timestamp(day).tz_localize(timezone).tz_convert("UTC")


@dataclass(frozen=True)
class HourlyGrid:
    """Grille horaire UTC [start, end) avec ses attributs en heure locale."""

    start_utc: pd.Timestamp
    end_utc: pd.Timestamp
    timezone: str

    @classmethod
    def from_local_dates(cls, start: dt.date, end: dt.date, timezone: str) -> HourlyGrid:
        """Grille couvrant les dates locales [start, end)."""
        return cls(local_date_to_utc(start, timezone), local_date_to_utc(end, timezone), timezone)

    def __len__(self) -> int:
        return int((self.end_utc - self.start_utc) / HOUR)

    @cached_property
    def times_utc(self) -> pd.DatetimeIndex:
        return pd.date_range(self.start_utc, self.end_utc, freq="h", inclusive="left")

    @cached_property
    def times_local(self) -> pd.DatetimeIndex:
        """Heure locale naïve du début de chaque intervalle."""
        return self.times_utc.tz_convert(self.timezone).tz_localize(None)

    @cached_property
    def hour_local(self) -> np.ndarray:
        return self.times_local.hour.to_numpy(np.int8)

    @cached_property
    def dow_local(self) -> np.ndarray:
        """Jour de semaine local, lundi = 0."""
        return self.times_local.day_of_week.to_numpy(np.int8)

    @cached_property
    def date_local(self) -> np.ndarray:
        return self.times_local.normalize().to_numpy()

    def positions(self, ts_utc: pd.Series | pd.DatetimeIndex | np.ndarray) -> np.ndarray:
        """Indice de ligne de chaque horodate UTC ; -1 si hors grille ou non alignée sur l'heure."""
        ts = pd.DatetimeIndex(ts_utc)
        if ts.tz is None:
            raise ValueError("Horodates UTC avec fuseau attendues")
        delta = (ts.tz_convert("UTC") - self.start_utc) / HOUR
        pos = np.asarray(delta, dtype="float64")
        ok = np.isfinite(pos) & (pos >= 0) & (pos < len(self)) & (pos == np.floor(pos))
        out = np.full(len(pos), -1, dtype=np.int64)
        out[ok] = pos[ok].astype(np.int64)
        return out

    def mask_between_local_dates(self, start: dt.date, end: dt.date) -> np.ndarray:
        """Lignes dont le début d'intervalle est dans les dates locales [start, end)."""
        lo, hi = local_date_to_utc(start, self.timezone), local_date_to_utc(end, self.timezone)
        t = self.times_utc
        return np.asarray((t >= lo) & (t < hi))


@dataclass
class PanelMatrices:
    """Panel complet tronçon x heure sous forme de matrices (lignes = grille, colonnes = tronçons).

    `k` vaut NaN partout où l'observation n'est pas valide ; `state` porte le motif (voir ObsState).
    """

    grid: HourlyGrid
    segments: np.ndarray                     # iu_ac dans l'ordre des colonnes
    k: np.ndarray                            # float32 (T, S)
    state: np.ndarray                        # int8 (T, S)
    q: np.ndarray | None = None              # float32 (T, S), informatif
    extra: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        shape = (len(self.grid), len(self.segments))
        for name in ("k", "state"):
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} : forme {getattr(self, name).shape} au lieu de {shape}")

    @cached_property
    def column_of(self) -> dict[int, int]:
        return {int(s): i for i, s in enumerate(self.segments)}

    def columns(self, iu_ac: list[int] | np.ndarray) -> np.ndarray:
        return np.array([self.column_of[int(s)] for s in iu_ac], dtype=np.int64)
