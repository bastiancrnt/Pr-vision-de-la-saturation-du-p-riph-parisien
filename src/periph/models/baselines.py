"""Références simples, à battre par tout modèle plus complexe.

- persistence : dernière valeur disponible (k à l'ancre) ;
- seasonal_naive : même heure de la veille / de la semaine précédente disponible à l'émission ;
- historical_profile : moyenne de la cible du pli d'entraînement par tronçon x jour x heure locale.
Les baselines n'imputent rien : une entrée manquante donne une prévision manquante (comptée à l'évaluation).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.models.base import ForecastModel, register


@register("persistence")
class PersistenceModel(ForecastModel):
    column = "k_lag_a0"

    def fit(self, train: pd.DataFrame, features: list[str], target: str) -> PersistenceModel:
        if self.column not in train.columns:
            raise ValueError(f"{self.name} : colonne {self.column} absente du dataset")
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return frame[self.column].to_numpy(dtype="float64")


@register("seasonal_naive")
class SeasonalNaiveModel(ForecastModel):
    def __init__(self, name: str, period_hours: int = 24) -> None:
        super().__init__(name, period_hours=period_hours)
        self.column = f"k_seasonal_{period_hours}h"

    def fit(self, train: pd.DataFrame, features: list[str], target: str) -> SeasonalNaiveModel:
        if self.column not in train.columns:
            raise ValueError(f"{self.name} : colonne {self.column} absente (vérifier temporal.seasonal_periods_hours)")
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return frame[self.column].to_numpy(dtype="float64")


@register("historical_profile")
class HistoricalProfileModel(ForecastModel):
    """Profil appris sur le pli ; repli tronçon x heure, puis tronçon, puis moyenne globale."""

    levels = (["iu_ac", "dow_local", "hour_local"], ["iu_ac", "hour_local"], ["iu_ac"])

    def fit(self, train: pd.DataFrame, features: list[str], target: str) -> HistoricalProfileModel:
        self.tables = [train.groupby(keys, observed=True)[target].mean().rename("pred") for keys in self.levels]
        self.global_mean = float(train[target].mean())
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        out = np.full(len(frame), np.nan)
        for keys, table in zip(self.levels, self.tables):
            todo = np.isnan(out)
            if not todo.any():
                break
            idx = pd.MultiIndex.from_frame(frame.loc[todo, keys]) if len(keys) > 1 else pd.Index(frame.loc[todo, keys[0]])
            out[todo] = table.reindex(idx).to_numpy(dtype="float64")
        out[np.isnan(out)] = self.global_mean
        return out
