"""Interface commune des modèles de prévision et registre des familles disponibles.

Un modèle reçoit un DataFrame de dataset (voir `periph.modeling.dataset`) et la liste des variables
autorisées ; il ne prépare pas lui-même les données. Toute transformation apprise (normalisation,
imputation, encodage) est ajustée dans `fit`, donc uniquement sur les lignes d'entraînement du pli.

Ajouter un modèle : écrire une classe héritant de `ForecastModel`, la décorer par `@register("kind")`,
puis la déclarer dans `models:` de la configuration.
"""
from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from periph.config import ModelSpec

REGISTRY: dict[str, type[ForecastModel]] = {}


class ForecastModel(ABC):
    """Contrat : fit(train, features, target) puis predict(frame) -> vecteur aligné sur frame."""

    def __init__(self, name: str, **params: Any) -> None:
        self.name = name
        self.params = params

    @abstractmethod
    def fit(self, train: pd.DataFrame, features: list[str], target: str) -> ForecastModel:
        ...

    @abstractmethod
    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        ...


def register(kind: str) -> Callable[[type[ForecastModel]], type[ForecastModel]]:
    def deco(cls: type[ForecastModel]) -> type[ForecastModel]:
        if kind in REGISTRY:
            raise ValueError(f"Famille de modèle déjà enregistrée : {kind}")
        REGISTRY[kind] = cls
        return cls
    return deco


class GroupedModel(ForecastModel):
    """Un modèle par groupe (sens ou tronçon) ; les groupes inconnus à l'entraînement donnent NaN."""

    def __init__(self, name: str, group_column: str, factory: Callable[[], ForecastModel]) -> None:
        super().__init__(name)
        self.group_column = group_column
        self.factory = factory
        self.models: dict[Any, ForecastModel] = {}

    def fit(self, train: pd.DataFrame, features: list[str], target: str) -> GroupedModel:
        for key, part in train.groupby(self.group_column, observed=True):
            self.models[key] = self.factory().fit(part, features, target)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        out = np.full(len(frame), np.nan)
        keys = frame[self.group_column].to_numpy()
        for key, model in self.models.items():
            m = keys == key
            if m.any():
                out[m] = model.predict(frame.loc[m])
        return out


GROUP_COLUMNS = {"direction": "direction", "segment": "iu_ac"}


def create_model(spec: ModelSpec, seed: int | None = None) -> ForecastModel:
    """Instancie le modèle décrit dans la configuration (avec regroupement éventuel).

    La graine du projet est transmise aux modèles qui acceptent un paramètre `seed`.
    """
    if spec.kind not in REGISTRY:
        raise ValueError(f"Famille de modèle inconnue : {spec.kind} (disponibles : {sorted(REGISTRY)})")
    cls = REGISTRY[spec.kind]
    params = dict(spec.params)
    if seed is not None and "seed" in inspect.signature(cls.__init__).parameters and "seed" not in params:
        params["seed"] = seed
    if spec.grouping == "global":
        return cls(spec.name, **params)
    if spec.grouping not in GROUP_COLUMNS:
        raise ValueError(f"Regroupement inconnu : {spec.grouping}")
    return GroupedModel(spec.name, GROUP_COLUMNS[spec.grouping], lambda: cls(spec.name, **params))
