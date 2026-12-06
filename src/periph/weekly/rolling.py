"""Stratégie C : nouvelle prévision hebdomadaire indépendante à chaque émission.

La prévision n'est pas contrainte par la prévision initiale A : le modèle (même spécification qu'une
méthode `weekly_regression` de A) est réajusté sur TOUTES les semaines disponibles à l'émission, y compris
celles de l'année cible ; le niveau de l'année en cours est donc réestimé (saut annuel pénalisé vers le
niveau de l'année précédente tant que peu de semaines sont observées).

Deux opérations distinctes (D21) :
- réentraînement : tous les `retrain_every_weeks` émissions (indépendant de la fréquence d'émission) ;
- actualisation des variables à chaque émission : anomalie récente r = sum a / sum (L_fit x m) sur les
  `anomaly_window_weeks` dernières semaines complètes de l'année (mêmes cellules valides), propagée avec
  une atténuation 0,5^((h - 1) / demi-vie) : L_C = L_modèle x (1 + (r - 1) x d(h)).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from periph.config import RollingMethodSpec, WeeklyMethodSpec
from periph.weekly.models import WeeklyRegression, make_model


@dataclass
class RollingForecaster:
    spec: RollingMethodSpec
    base: WeeklyMethodSpec
    retrain_every: int
    min_weeks: int
    model: WeeklyRegression | None = None
    trained_cutoff: pd.Timestamp | None = None
    n_fits: int = 0
    _fitted_year: np.ndarray | None = field(default=None, repr=False)

    @property
    def version(self) -> str:
        return f"{self.model.version if self.model else 'unfitted'}+anom{self.spec.anomaly_window_weeks}"

    def needs_retrain(self, sequence: int) -> bool:
        return self.model is None or (sequence - 1) % self.retrain_every == 0

    def retrain(self, history: pd.DataFrame, year_targets: pd.DataFrame, cutoff: pd.Timestamp) -> None:
        """Réajuste le modèle ; `year_targets` : toutes les (unité, semaine) de l'année, ordre (U, W)."""
        self.model = make_model(self.spec.name, "weekly_regression", self.base.params, self.min_weeks).fit(history)
        self.trained_cutoff = cutoff
        self.n_fits += 1
        self._fitted_year = self.model.predict(year_targets)

    def forecast(self, shape_uw: tuple[int, int], actual: np.ndarray, factor: np.ndarray, pair_ok: np.ndarray,
                 n_completed: int, target_cols: np.ndarray, horizon: np.ndarray,
                 pair_weight: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Prévisions (U, n_cibles) et nombre de semaines utilisées pour l'anomalie (poids facultatifs)."""
        level = self._fitted_year.reshape(shape_uw)
        out = level[:, target_cols].copy()
        w = self.spec.anomaly_window_weeks
        n_pairs = np.zeros(shape_uw[0], dtype=np.int64)
        if w > 0 and n_completed > 0:
            sl = slice(max(0, n_completed - w), n_completed)
            ok = pair_ok[:, sl] & np.isfinite(level[:, sl])
            n_pairs = ok.sum(axis=1)
            wt = np.ones(ok.shape) if pair_weight is None else pair_weight[:, sl]
            with np.errstate(invalid="ignore", divide="ignore"):
                r = (np.where(ok, wt * actual[:, sl], 0).sum(axis=1)
                     / np.where(ok, wt * level[:, sl] * factor[:, sl], 0).sum(axis=1))
            r = np.where((n_pairs > 0) & np.isfinite(r), r, 1.0)
            hl = self.spec.anomaly_half_life_weeks
            d = np.ones(len(horizon)) if hl is None else 0.5 ** (np.maximum(horizon - 1, 0) / hl)
            out = out * (1 + (r[:, None] - 1) * d[None, :])
        return out, n_pairs
