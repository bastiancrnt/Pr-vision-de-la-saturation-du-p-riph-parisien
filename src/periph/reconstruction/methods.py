"""Méthodes de reconstruction des observations manquantes de k.

Toutes les méthodes travaillent sur l'écart au profil historique (résidu) : le profil porte la forme
journalière et hebdomadaire, la méthode n'estime que la déviation du moment.

| méthode                 | information utilisée                                   | causale |
|-------------------------|--------------------------------------------------------|---------|
| neighbour_residual      | résidus des voisins du même anneau à la même heure     | oui     |
| profile_context         | résidu récent du tronçon avant l'interruption, amorti  | oui     |
| residual_interpolation  | résidus avant ET après l'interruption                  | non     |

« Causale » : n'utilise que des informations disponibles à l'heure reconstruite ; seules ces méthodes
alimentent les variables explicatives (série `k_causal`). La série `k_offline` (reconstruction historique)
peut utiliser l'interpolation. Les cibles reconstruites ne servent jamais à l'évaluation.

Éligibilité (seuil unique `reconstruction.max_gap_hours`, provisoire : 24 h) :
- hors ligne (reconstruction historique, `k_offline`) : cellule non valide d'une interruption dont la durée
  TOTALE, connue a posteriori, ne dépasse pas le seuil ; une interruption contenant une fermeture, ou
  tronquée par le bord de la grille (durée réelle inconnue), n'est jamais reconstruite ;
- causale (conditions réelles de prévision, `k_causal`) : cellule non valide, non barrée, dont l'ancienneté
  depuis la dernière observation valide ne dépasse pas le seuil. En temps réel la durée totale d'une
  interruption est inconnue : les premières heures d'une longue panne sont donc reconstruites, les suivantes
  non. C'est voulu : seule l'information disponible à l'heure reconstruite est utilisée.
Les paramètres (profil, coefficients de voisinage) sont ajustés sur la seule période de préparation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import pandas as pd

from periph.config import ReconstructionConfig
from periph.grid import PanelMatrices
from periph.profiles import fit_profile, profile_matrix
from periph.quality.states import CAUSAL_METHODS, METHOD_SOURCES, ObsState, ValueSource
from periph.topology import neighbour_mean


@dataclass
class ReconstructionModel:
    """Paramètres ajustés sur la période de préparation."""

    profile: np.ndarray                    # (S, 168)
    beta: np.ndarray                       # (S,) coefficient résidu voisin -> résidu tronçon
    n_fit_points: np.ndarray               # (S,) points ayant servi à estimer beta
    neighbour_cols: list[np.ndarray]       # colonnes voisines de chaque tronçon

    def save(self, path: Path) -> None:
        lengths = np.array([len(c) for c in self.neighbour_cols])
        flat = np.concatenate(self.neighbour_cols) if lengths.sum() else np.array([], dtype=np.int64)
        np.savez_compressed(path, profile=self.profile, beta=self.beta, n_fit_points=self.n_fit_points,
                            nb_lengths=lengths, nb_flat=flat)

    @classmethod
    def load(cls, path: Path) -> ReconstructionModel:
        z = np.load(path)
        cols = np.split(z["nb_flat"], np.cumsum(z["nb_lengths"])[:-1]) if len(z["nb_lengths"]) else []
        return cls(z["profile"], z["beta"], z["n_fit_points"], [c.astype(np.int64) for c in cols])


@dataclass
class ReconstructionResult:
    k_offline: np.ndarray       # (T, S) float32 : observé + reconstruit hors ligne
    source_offline: np.ndarray  # (T, S) int8 : ValueSource
    k_causal: np.ndarray        # (T, S) float32 : observé + reconstruit de façon causale
    source_causal: np.ndarray   # (T, S) int8


# --------------------------------------------------------------------------- briques
def last_valid_index(valid: np.ndarray, strict: bool) -> np.ndarray:
    """Indice de la dernière ligne valide <= t (ou < t si strict) par colonne ; -1 si aucune."""
    idx = np.where(valid, np.arange(valid.shape[0])[:, None], -1)
    acc = np.maximum.accumulate(idx, axis=0)
    if strict:
        acc = np.vstack([np.full((1, valid.shape[1]), -1), acc[:-1]])
    return acc


def next_valid_index(valid: np.ndarray, strict: bool) -> np.ndarray:
    """Indice de la prochaine ligne valide >= t (ou > t si strict) ; -1 si aucune."""
    n = valid.shape[0]
    rev = last_valid_index(valid[::-1], strict)[::-1]
    return np.where(rev >= 0, n - 1 - rev, -1)


def _gather(mat: np.ndarray, rows: np.ndarray) -> np.ndarray:
    out = np.take_along_axis(mat, np.maximum(rows, 0), axis=0).astype(np.float32)
    out[rows < 0] = np.nan
    return out


# --------------------------------------------------------------------------- ajustement
def fit_reconstruction(k: np.ndarray, slots: np.ndarray, fit_rows: np.ndarray,
                       neighbour_cols: list[np.ndarray], cfg: ReconstructionConfig) -> ReconstructionModel:
    """Profil et coefficients de voisinage, estimés sur les seules lignes `fit_rows`."""
    profile = fit_profile(k, slots, fit_rows)
    resid = k - profile_matrix(profile, slots)
    nb = neighbour_mean(resid, neighbour_cols)
    r, x = resid[fit_rows], nb[fit_rows]
    both = np.isfinite(r) & np.isfinite(x)
    n_pts = both.sum(axis=0)
    num = np.where(both, r * x, 0.0).sum(axis=0, dtype="float64")
    den = np.where(both, x * x, 0.0).sum(axis=0, dtype="float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = np.where((n_pts >= cfg.min_fit_points) & (den > 0), num / den, np.nan)
    return ReconstructionModel(profile, beta, n_pts, neighbour_cols)


# --------------------------------------------------------------------------- estimations
def estimate(method: str, k: np.ndarray, slots: np.ndarray, model: ReconstructionModel,
             cfg: ReconstructionConfig) -> np.ndarray:
    """Estimation de k en toute cellule par une méthode (NaN si la méthode n'a pas l'information)."""
    prof = profile_matrix(model.profile, slots)
    resid = k - prof
    valid = np.isfinite(k)
    if method == "neighbour_residual":
        return prof + model.beta[None, :].astype(np.float32) * neighbour_mean(resid, model.neighbour_cols)
    if method == "profile_context":
        c = cfg.context_hours
        r0 = np.where(valid, resid, 0.0).astype("float64")
        cs = np.vstack([np.zeros((1, k.shape[1])), np.cumsum(r0, axis=0)])
        cn = np.vstack([np.zeros((1, k.shape[1])), np.cumsum(valid, axis=0)])
        hi = np.arange(1, k.shape[0] + 1)
        lo = np.maximum(hi - c, 0)
        n = cn[hi] - cn[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            ctx_at = np.where(valid & (n > 0), (cs[hi] - cs[lo]) / np.maximum(n, 1), np.nan)
        prev = last_valid_index(valid, strict=True)
        ctx = _gather(ctx_at, prev)
        age = (np.arange(k.shape[0])[:, None] - prev).astype(np.float32)
        decay = np.exp(-age / np.float32(cfg.context_decay_hours))
        ctx = np.where(np.isfinite(ctx), ctx * decay, 0.0).astype(np.float32)
        return prof + ctx
    if method == "residual_interpolation":
        prev = last_valid_index(valid, strict=True)
        nxt = next_valid_index(valid, strict=True)
        r_prev, r_next = _gather(resid, prev), _gather(resid, nxt)
        t = np.arange(k.shape[0])[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            w = ((t - prev) / np.maximum(nxt - prev, 1)).astype(np.float32)
        out = prof + r_prev + w * (r_next - r_prev)
        out[(prev < 0) | (nxt < 0)] = np.nan
        return out
    raise ValueError(f"Méthode de reconstruction inconnue : {method}")


def fill(k: np.ndarray, eligible: np.ndarray, methods: list[str], estimates: dict[str, np.ndarray],
         k_bounds: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Complète les cellules éligibles par la première méthode disponible (ordre de priorité)."""
    out = k.copy()
    src = np.where(np.isfinite(k), ValueSource.OBSERVED, ValueSource.MISSING).astype(np.int8)
    todo = eligible & ~np.isfinite(k)
    for m in methods:
        est = estimates[m]
        hit = todo & np.isfinite(est)
        out[hit] = np.clip(est[hit], *k_bounds)
        src[hit] = METHOD_SOURCES[m]
        todo &= ~hit
    return out, src


def reconstructable_gaps(gaps: pd.DataFrame, max_gap_hours: int) -> pd.DataFrame:
    """Interruptions reconstructibles hors ligne : durée <= seuil, sans fermeture, entièrement dans la grille."""
    if gaps.empty:
        return gaps
    ok = ((gaps["length_h"] <= max_gap_hours) & (gaps["category"] != "closure")
          & ~gaps["touches_start"].astype(bool) & ~gaps["touches_end"].astype(bool))
    return gaps[ok]


def offline_eligibility(panel: PanelMatrices, gaps: pd.DataFrame, max_gap_hours: int) -> np.ndarray:
    """Matrice (T, S) : cellules appartenant à une interruption reconstructible hors ligne."""
    out = np.zeros(panel.k.shape, dtype=bool)
    col_of = panel.column_of
    for g in reconstructable_gaps(gaps, max_gap_hours).itertuples(index=False):
        out[g.start_index:g.end_index, col_of[int(g.iu_ac)]] = True
    return out


def causal_eligibility(k: np.ndarray, state: np.ndarray, max_gap_hours: int) -> np.ndarray:
    """Matrice (T, S) : cellules reconstructibles en temps réel (ancienneté <= seuil, non barrées)."""
    prev = last_valid_index(np.isfinite(k), strict=True)
    age = np.arange(k.shape[0])[:, None] - prev
    return (state != ObsState.CLOSED) & (prev >= 0) & (age <= max_gap_hours)


def reconstruct(k: np.ndarray, state: np.ndarray, offline_eligible: np.ndarray, slots: np.ndarray,
                model: ReconstructionModel, cfg: ReconstructionConfig,
                k_bounds: tuple[float, float]) -> ReconstructionResult:
    """Produit les séries hors ligne et causale avec l'origine de chaque valeur."""
    for m in cfg.causal_methods:
        if m not in CAUSAL_METHODS:
            raise ValueError(f"reconstruction.causal_methods : {m} n'est pas causale")
    if not cfg.enabled:
        src = np.where(np.isfinite(k), ValueSource.OBSERVED, ValueSource.MISSING).astype(np.int8)
        return ReconstructionResult(k.copy(), src, k.copy(), src.copy())
    methods = list(dict.fromkeys(cfg.offline_methods + cfg.causal_methods))
    estimates = {m: estimate(m, k, slots, model, cfg) for m in methods}

    k_off, src_off = fill(k, offline_eligible, cfg.offline_methods, estimates, k_bounds)
    causal_ok = causal_eligibility(k, state, cfg.max_gap_hours)
    k_cau, src_cau = fill(k, causal_ok, cfg.causal_methods, estimates, k_bounds)
    return ReconstructionResult(k_off, src_off, k_cau, src_cau)
