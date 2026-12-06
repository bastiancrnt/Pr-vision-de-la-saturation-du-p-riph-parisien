"""Stratégie B : correction hebdomadaire de la prévision annuelle initiale (A), qui reste figée.

À chaque émission, les écarts sont mesurés sur les dernières semaines complètes de l'année cible :
réel a_j (moyenne observée sur les cellules valides) et prévision A comparable f_j = L_A,j x m_j (même
ensemble de tronçons et d'heures valides, voir `ShapeModel.matched_factor`). Seules les semaines dont la
couverture atteint `min_pair_coverage` comptent. Fenêtre = les `window_weeks` dernières semaines complètes
(semaines calendaires : une semaine inutilisable n'est pas remplacée par une plus ancienne).

Poids de récence : uniformes, ou exponentiels w = 0,5^(âge / demi-vie) (âge 0 = semaine la plus récente).
- additive : delta = sum w (a - f) / sum w m ;  L_B = L_A + delta x d(h)
- multiplicative : c = sum w a / sum w f ;      L_B = L_A x (1 + (c - 1) x d(h))
Atténuation avec l'horizon : d(h) = 1 (`none`) ou 0,5^((h - 1) / demi-vie) (`exponential`).
Sans semaine comparable, L_B = L_A. La stratégie B dépend explicitement de A (`base_method`).
Poids facultatifs par semaine (`pair_weight`, D25 : semaines reconstruites pondérées) multipliés aux poids de récence.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CorrectionSpec:
    method: str                              # additive | multiplicative
    window_weeks: int
    weighting: str = "uniform"               # uniform | exponential
    recency_half_life_weeks: float | None = None
    horizon_decay: str = "none"              # none | exponential
    decay_half_life_weeks: float | None = None

    def __post_init__(self) -> None:
        if self.method not in {"additive", "multiplicative"} or self.window_weeks < 1:
            raise ValueError(f"Correction invalide : {self}")
        if self.weighting not in {"uniform", "exponential"} or self.horizon_decay not in {"none", "exponential"}:
            raise ValueError(f"Correction invalide : {self}")
        if self.weighting == "exponential" and not self.recency_half_life_weeks:
            raise ValueError("weighting exponential : recency_half_life_weeks requis")
        if self.horizon_decay == "exponential" and not self.decay_half_life_weeks:
            raise ValueError("horizon_decay exponential : decay_half_life_weeks requis")

    @property
    def name(self) -> str:
        parts = [self.method[:4], f"w{self.window_weeks}"]
        if self.weighting == "exponential":
            parts.append(f"rec{self.recency_half_life_weeks:g}")
        if self.horizon_decay == "exponential":
            parts.append(f"dec{self.decay_half_life_weeks:g}")
        return "_".join(parts)


def expand_variants(variants: list[dict]) -> list[CorrectionSpec]:
    """Développe chaque famille (valeurs listes -> produit cartésien) ; doublons retirés."""
    out: dict[str, CorrectionSpec] = {}
    for v in variants:
        keys = list(v)
        values = [x if isinstance(x, list) else [x] for x in v.values()]
        for combo in itertools.product(*values):
            spec = CorrectionSpec(**dict(zip(keys, combo)))
            out.setdefault(spec.name, spec)
    return list(out.values())


def recency_weights(n: int, spec: CorrectionSpec) -> np.ndarray:
    """Poids des n dernières semaines, de la plus ancienne à la plus récente."""
    age = np.arange(n)[::-1].astype("float64")
    if spec.weighting == "exponential":
        return 0.5 ** (age / spec.recency_half_life_weeks)
    return np.ones(n)


def horizon_decay(horizon: np.ndarray, spec: CorrectionSpec) -> np.ndarray:
    if spec.horizon_decay == "exponential":
        return 0.5 ** (np.maximum(horizon - 1, 0) / spec.decay_half_life_weeks)
    return np.ones(len(horizon))


def correct(base: np.ndarray, actual: np.ndarray, base_matched: np.ndarray, factor: np.ndarray,
            pair_ok: np.ndarray, n_completed: int, target_cols: np.ndarray, horizon: np.ndarray,
            spec: CorrectionSpec, pair_weight: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Prévisions corrigées (U, n_cibles) et nombre de semaines comparées par unité.

    `base`, `actual`, `base_matched`, `factor`, `pair_ok` : matrices (U, W) de l'année cible ;
    `n_completed` : nombre de semaines de l'année entièrement disponibles à l'émission.
    """
    lo = max(0, n_completed - spec.window_weeks)
    sl = slice(lo, n_completed)
    w = recency_weights(n_completed - lo, spec)[None, :] * pair_ok[:, sl]
    if pair_weight is not None:
        w = w * np.where(pair_ok[:, sl], pair_weight[:, sl], 0.0)
    a = np.where(pair_ok[:, sl], actual[:, sl], 0.0)
    f = np.where(pair_ok[:, sl], base_matched[:, sl], 0.0)
    m = np.where(pair_ok[:, sl], factor[:, sl], 0.0)
    n_pairs = pair_ok[:, sl].sum(axis=1)
    d = horizon_decay(horizon, spec)[None, :]
    target = base[:, target_cols]
    with np.errstate(invalid="ignore", divide="ignore"):
        if spec.method == "additive":
            delta = np.where(n_pairs > 0, (w * (a - f)).sum(axis=1) / (w * m).sum(axis=1), 0.0)
            out = target + delta[:, None] * d
        else:
            c = np.where(n_pairs > 0, (w * a).sum(axis=1) / (w * f).sum(axis=1), 1.0)
            c = np.where(np.isfinite(c), c, 1.0)
            out = target * (1 + (c[:, None] - 1) * d)
    return out, n_pairs
