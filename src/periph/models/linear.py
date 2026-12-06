"""Régression ridge (forme fermée, numpy) : premier modèle statistique multivarié.

Prétraitements appris sur l'entraînement uniquement : moyennes d'imputation, indicateurs de valeur
manquante, encodage one-hot des catégorielles, centrage-réduction. Sans dépendance externe ni GPU.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.models.base import ForecastModel, register


@register("ridge")
class RidgeModel(ForecastModel):
    def __init__(self, name: str, alpha: float = 1.0, max_train_rows: int | None = None,
                 features: list[str] | None = None, seed: int = 0) -> None:
        super().__init__(name, alpha=alpha, max_train_rows=max_train_rows, features=features, seed=seed)

    def _design(self, frame: pd.DataFrame, fit: bool) -> np.ndarray:
        parts, names = [], []
        for c in self.columns:
            s = frame[c]
            if isinstance(s.dtype, pd.CategoricalDtype):
                cats = self.categories[c] if not fit else list(s.cat.categories)
                if fit:
                    self.categories[c] = cats
                for cat in cats[1:]:  # première modalité = référence
                    parts.append((s == cat).to_numpy(dtype="float64"))
                    names.append(f"{c}={cat}")
            else:
                v = s.to_numpy(dtype="float64", na_value=np.nan)
                if fit:
                    self.fill[c] = float(np.nanmean(v)) if np.isfinite(v).any() else 0.0
                    self.has_missing[c] = bool(np.isnan(v).any())
                miss = np.isnan(v)
                parts.append(np.where(miss, self.fill[c], v))
                names.append(c)
                if self.has_missing[c]:
                    parts.append(miss.astype("float64"))
                    names.append(f"{c}__missing")
        if fit:
            self.design_names = names
        return np.column_stack(parts) if parts else np.zeros((len(frame), 0))

    def fit(self, train: pd.DataFrame, features: list[str], target: str) -> RidgeModel:
        wanted = self.params["features"] or features
        self.columns = [c for c in wanted if c in train.columns]
        self.categories: dict[str, list] = {}
        self.fill: dict[str, float] = {}
        self.has_missing: dict[str, bool] = {}
        cap = self.params["max_train_rows"]
        if cap and len(train) > cap:
            train = train.sample(n=int(cap), random_state=self.params["seed"])
        x = self._design(train, fit=True)
        y = train[target].to_numpy(dtype="float64")
        self.mu = x.mean(axis=0)
        self.sd = x.std(axis=0)
        self.sd[self.sd == 0] = 1.0
        z = (x - self.mu) / self.sd
        y_mean = y.mean()
        gram = z.T @ z + self.params["alpha"] * np.eye(z.shape[1])
        self.coef = np.linalg.solve(gram, z.T @ (y - y_mean))
        self.intercept = y_mean
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        z = (self._design(frame, fit=False) - self.mu) / self.sd
        return z @ self.coef + self.intercept

    def coefficients(self) -> pd.Series:
        """Coefficients sur variables standardisées (lecture de l'importance relative)."""
        return pd.Series(self.coef, index=self.design_names).sort_values(key=np.abs, ascending=False)
