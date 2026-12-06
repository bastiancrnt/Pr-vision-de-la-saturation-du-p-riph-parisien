"""Découpages chronologiques, période de préparation et garde-fous contre l'usage du backtest.

- Validation à fenêtre croissante : chaque pli entraîne sur [train_start, train_end) et valide sur
  [train_end, valid_end) (bornes en dates locales). Aucun découpage aléatoire.
- Période de préparation : [plus petit train_start, plus petit train_end). Tous les paramètres appris
  hors modèles (sélection des tronçons, coefficients de reconstruction, profils, corrélations) y sont
  ajustés. Elle précède toutes les périodes de validation : aucun pli n'est contaminé.
- Les cibles de la période de backtest ne peuvent apparaître dans aucun jeu de développement.
- `training.start_date` (facultatif) relève le début d'entraînement des plis et du backtest SANS modifier la
  période de préparation : sélection, profils, reconstruction et datasets restent identiques, donc les jeux
  d'évaluation aussi. Sert à comparer un entraînement incluant 2020-2021 et un entraînement débutant en 2022.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from periph.config import Settings
from periph.grid import HOUR, local_date_to_utc


class LeakageError(RuntimeError):
    """Violation d'une règle de séparation temporelle."""


@dataclass(frozen=True)
class TimeFold:
    name: str
    train_start: pd.Timestamp     # UTC, inclus
    train_end: pd.Timestamp       # UTC, exclu
    valid_start: pd.Timestamp     # UTC, inclus (train_end + écart éventuel)
    valid_end: pd.Timestamp       # UTC, exclu


def training_start(fold_train_start: dt.date, settings: Settings) -> dt.date:
    """Début d'entraînement effectif : début du pli, relevé par `training.start_date` le cas échéant."""
    floor = settings.training.start_date
    return fold_train_start if floor is None else max(fold_train_start, floor)


def build_folds(settings: Settings) -> list[TimeFold]:
    """Plis de développement définis dans `splits.folds` (plancher `training.start_date` appliqué)."""
    tz = settings.time.source_timezone
    gap = settings.splits.gap_hours * HOUR
    folds = []
    for f in settings.splits.folds:
        train_end = local_date_to_utc(f.train_end, tz)
        folds.append(TimeFold(f.name, local_date_to_utc(training_start(f.train_start, settings), tz),
                              train_end - gap, train_end, local_date_to_utc(f.valid_end, tz)))
    return folds


def backtest_fold(settings: Settings) -> TimeFold:
    """Pli final : entraînement sur toute la période de développement, test sur la période réservée."""
    if not settings.periods.backtest_enabled:
        raise LeakageError("Backtest final non autorisé (periods.backtest_enabled = false)")
    tz = settings.time.source_timezone
    p = settings.periods
    start = training_start(min(f.train_start for f in settings.splits.folds), settings)
    return TimeFold("final_backtest", local_date_to_utc(start, tz), local_date_to_utc(p.development_end, tz),
                    local_date_to_utc(p.backtest_start, tz), local_date_to_utc(p.backtest_end, tz))


def preparation_window(settings: Settings) -> tuple[pd.Timestamp, pd.Timestamp]:
    """[début, fin) UTC de la période où sont ajustés les paramètres de préparation."""
    tz = settings.time.source_timezone
    start = min(f.train_start for f in settings.splits.folds)
    end = min(f.train_end for f in settings.splits.folds)
    return local_date_to_utc(start, tz), local_date_to_utc(end, tz)


def fold_masks(target_ts: pd.Series, fold: TimeFold) -> tuple[np.ndarray, np.ndarray]:
    """Masques entraînement / validation selon l'horodate de la CIBLE."""
    t = pd.DatetimeIndex(target_ts)
    train = np.asarray((t >= fold.train_start) & (t < fold.train_end))
    valid = np.asarray((t >= fold.valid_start) & (t < fold.valid_end))
    if (train & valid).any():
        raise LeakageError(f"Pli {fold.name} : lignes à la fois en entraînement et en validation")
    return train, valid


def assert_development_only(ts: pd.Series | pd.DatetimeIndex, settings: Settings, what: str) -> None:
    """Lève LeakageError si une horodate tombe dans la période réservée au backtest."""
    tz = settings.time.source_timezone
    lo = local_date_to_utc(settings.periods.backtest_start, tz)
    hi = local_date_to_utc(settings.periods.backtest_end, tz)
    t = pd.DatetimeIndex(ts)
    n = int(((t >= lo) & (t < hi)).sum())
    if n:
        raise LeakageError(f"{what} : {n} horodates dans la période réservée au backtest final")


def assert_fit_before(ts: pd.Series | pd.DatetimeIndex, cutoff: pd.Timestamp, what: str) -> None:
    """Lève LeakageError si des données postérieures à `cutoff` ont servi à un ajustement."""
    t = pd.DatetimeIndex(ts)
    n = int((t >= cutoff).sum())
    if n:
        raise LeakageError(f"{what} : {n} observations postérieures à la fin de la période d'ajustement {cutoff}")
