"""Modèles hebdomadaires de niveau (une série par unité : cercle ou tronçon).

Interface commune : `fit(history)` puis `predict(targets)`.
- `history` : une ligne par (unit_id, semaine) utilisable, colonne `y` (moyenne hebdomadaire de k) et
  variables calendaires de la semaine ; uniquement des semaines disponibles à la date d'ajustement. Colonne
  facultative `weight` (D25, pondération des semaines reconstruites ; absente ou 1 : résultats inchangés).
- `targets` : (unit_id, semaine) à prévoir et leurs variables calendaires (connues à l'avance).

Références (stratégie A, D21) :
- `historical_mean` : moyenne des `lookback_weeks` dernières semaines utilisables ;
- `same_week` : moyenne de la même semaine ISO des `n_years` dernières années disponibles (semaine 53 ->
  semaine 52 si absente) ; repli sur `historical_mean` ;
- `weekly_regression` : régression ridge par unité, cible log(k) (option), avec
  niveau annuel (`year_steps` : sauts d'une année à l'autre, pénalisés vers 0 -> une année sans données
  reprend le niveau de la précédente ; `trend` : tendance linéaire extrapolée ; `constant`),
  saisonnalité de Fourier sur la position dans l'année ISO (années de 53 semaines incluses) et variables
  calendaires (`calendar_features`). Mêmes spécifications réutilisées par la stratégie C.
"""
from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd

LOG_FLOOR = 0.1       # plancher de k avant passage au logarithme (k = 0 possible)


def weights_of(frame: pd.DataFrame) -> np.ndarray:
    """Poids des semaines d'historique (1 si la colonne est absente)."""
    if "weight" not in frame:
        return np.ones(len(frame))
    return frame["weight"].to_numpy("float64")


def weighted_mean(y: pd.Series, w: np.ndarray) -> float:
    ok = np.isfinite(y.to_numpy("float64")) & (w > 0)
    return float(np.average(y.to_numpy("float64")[ok], weights=w[ok])) if ok.any() else np.nan


def params_version(kind: str, params: dict[str, Any]) -> str:
    digest = hashlib.sha1(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:8]
    return f"{kind}:{digest}"


class WeeklyModel(ABC):
    kind = ""

    def __init__(self, name: str, **params: Any) -> None:
        self.name = name
        self.params = params

    @property
    def version(self) -> str:
        return params_version(self.kind, self.params)

    @abstractmethod
    def fit(self, history: pd.DataFrame) -> WeeklyModel: ...

    @abstractmethod
    def predict(self, targets: pd.DataFrame) -> np.ndarray: ...


class HistoricalMean(WeeklyModel):
    kind = "historical_mean"

    def fit(self, history: pd.DataFrame) -> HistoricalMean:
        n = int(self.params.get("lookback_weeks", 52))
        h = history.sort_values("week_start").assign(_w=weights_of(history.sort_values("week_start")))
        self.level = h.groupby("unit_id")[["y", "_w"]].apply(
            lambda g: weighted_mean(g["y"].tail(n), g["_w"].tail(n).to_numpy()))
        return self

    def predict(self, targets: pd.DataFrame) -> np.ndarray:
        return targets["unit_id"].map(self.level).to_numpy("float64")


class SameWeek(WeeklyModel):
    kind = "same_week"

    def fit(self, history: pd.DataFrame) -> SameWeek:
        self.history = history[["unit_id", "iso_year", "iso_week", "y"]].assign(_w=weights_of(history))
        self.fallback = HistoricalMean(self.name, lookback_weeks=52).fit(history)
        return self

    def predict(self, targets: pd.DataFrame) -> np.ndarray:
        n_years = int(self.params.get("n_years", 2))
        h = self.history
        out = np.full(len(targets), np.nan)
        for week in (targets["iso_week"].unique()):
            rows = (targets["iso_week"] == week).to_numpy()
            src = h[h["iso_week"] == week]
            if src.empty and week == 53:
                src = h[h["iso_week"] == 52]
            src = src[src["iso_year"] < targets.loc[rows, "iso_year"].min()]
            last = src.sort_values("iso_year").groupby("unit_id").tail(n_years)
            means = last.groupby("unit_id")[["y", "_w"]].apply(lambda g: weighted_mean(g["y"], g["_w"].to_numpy()))
            out[rows] = targets.loc[rows, "unit_id"].map(means).to_numpy("float64")
        fb = self.fallback.predict(targets)
        return np.where(np.isfinite(out), out, fb)


class WeeklyRegression(WeeklyModel):
    kind = "weekly_regression"

    def _p(self, key: str, default: Any) -> Any:
        return self.params.get(key, default)

    def _design(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Matrice de régression et pénalités par colonne (constante et tendance non pénalisées)."""
        cols, pen = [np.ones(len(frame))], [0.0]
        level = self._p("level", "year_steps")
        if level == "year_steps":
            for y in self.years[1:]:
                cols.append((frame["iso_year"].to_numpy() >= y).astype("float64"))
                pen.append(float(self._p("level_alpha", 5.0)))
        elif level == "trend":
            t = (pd.DatetimeIndex(frame["week_start"]) - self.t0).days.to_numpy() / 365.25
            cols.append(t)
            pen.append(0.0)
        elif level != "constant":
            raise ValueError(f"weekly_regression : level inconnu {level!r}")
        alpha = float(self._p("ridge_alpha", 1.0))
        pos = frame["year_fraction"].to_numpy("float64")
        for k in range(1, int(self._p("fourier_harmonics", 4)) + 1):
            cols += [np.sin(2 * np.pi * k * pos), np.cos(2 * np.pi * k * pos)]
            pen += [alpha, alpha]
        for name in self._p("calendar_features", []):
            s = frame[name]
            if isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object:
                cats = list(s.cat.categories) if isinstance(s.dtype, pd.CategoricalDtype) else sorted(s.unique())
                for c in cats[1:]:
                    cols.append((s == c).to_numpy("float64"))
                    pen.append(alpha)
            else:
                cols.append(s.to_numpy("float64"))
                pen.append(alpha)
        return np.column_stack(cols), np.asarray(pen)

    def _transform(self, y: np.ndarray) -> np.ndarray:
        return np.log(np.maximum(y, LOG_FLOOR)) if self._p("log_target", True) else y

    def _inverse(self, z: np.ndarray) -> np.ndarray:
        return np.exp(z) if self._p("log_target", True) else z

    def fit(self, history: pd.DataFrame) -> WeeklyRegression:
        min_weeks = int(self._p("min_weeks", 26))
        self.years = sorted(history["iso_year"].unique().tolist())
        self.t0 = pd.Timestamp(history["week_start"].min())
        self.coefs: dict[str, np.ndarray] = {}
        for unit, g in history.groupby("unit_id", sort=False):
            g = g[np.isfinite(g["y"])]
            if len(g) < min_weeks:
                continue
            x, pen = self._design(g)
            z = self._transform(g["y"].to_numpy("float64"))
            sw = np.sqrt(weights_of(g))[:, None]          # moindres carrés pondérés (poids 1 : inchangé)
            # Ridge par moindres carrés augmentés (solution de norme minimale si colonne absente).
            xa = np.vstack([x * sw, np.diag(np.sqrt(pen))])
            za = np.r_[z * sw[:, 0], np.zeros(len(pen))]
            self.coefs[str(unit)] = np.linalg.lstsq(xa, za, rcond=None)[0]
        return self

    def predict(self, targets: pd.DataFrame) -> np.ndarray:
        out = np.full(len(targets), np.nan)
        if not len(targets):
            return out
        x, _ = self._design(targets)
        units = targets["unit_id"].astype(str).to_numpy()
        for unit, beta in self.coefs.items():
            rows = units == unit
            if rows.any():
                out[rows] = self._inverse(x[rows] @ beta)
        return out


MODEL_KINDS: dict[str, type[WeeklyModel]] = {
    "historical_mean": HistoricalMean,
    "same_week": SameWeek,
    "weekly_regression": WeeklyRegression,
}


def make_model(name: str, kind: str, params: dict[str, Any], min_weeks: int | None = None) -> WeeklyModel:
    params = dict(params)
    if kind == "weekly_regression" and min_weeks is not None:
        params.setdefault("min_weeks", min_weeks)
    return MODEL_KINDS[kind](name, **params)
