"""Évaluation des méthodes de reconstruction par masquage d'observations réelles.

Pour chaque durée L : des blocs de L heures entièrement observées (avec une heure valide avant et après,
pour que toutes les méthodes soient comparables) sont tirés dans la période de préparation, masqués,
puis reconstruits. Le modèle de reconstruction est RÉAJUSTÉ sur les données masquées : les valeurs
cachées n'influencent jamais leur propre estimation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.config import ReconstructionConfig
from periph.reconstruction.methods import estimate, fill, fit_reconstruction


def sample_blocks(valid: np.ndarray, length: int, n: int, max_cells: int,
                  rng: np.random.Generator) -> list[tuple[int, int]]:
    """Blocs (colonne, début) disjoints de `length` heures valides encadrés par deux heures valides."""
    win = length + 2
    cs = np.vstack([np.zeros((1, valid.shape[1]), dtype=np.int64), np.cumsum(valid, axis=0)])
    full = (cs[win:] - cs[:-win]) == win          # fenêtre [t, t + win) entièrement valide
    cand_t, cand_c = np.nonzero(full)
    if not len(cand_t):
        return []
    order = rng.permutation(len(cand_t))
    taken: dict[int, list[tuple[int, int]]] = {}
    blocks: list[tuple[int, int]] = []
    budget = max_cells
    for i in order:
        if len(blocks) >= n or budget < length:
            break
        c, start = int(cand_c[i]), int(cand_t[i]) + 1  # +1 : l'heure de contexte précède le bloc
        if any(not (start + length + 1 <= s - 1 or e + 1 <= start - 1) for s, e in taken.get(c, [])):
            continue
        taken.setdefault(c, []).append((start, start + length))
        blocks.append((c, start))
        budget -= length
    return blocks


def evaluate_reconstruction(k: np.ndarray, slots: np.ndarray, neighbour_cols: list[np.ndarray],
                            cfg: ReconstructionConfig, k_bounds: tuple[float, float], seed: int) -> pd.DataFrame:
    """Erreurs (MAE, RMSE, biais, taux de couverture) par méthode et durée masquée.

    `k` doit être restreint à la période de préparation (lignes contiguës).
    """
    rng = np.random.default_rng(seed)
    valid = np.isfinite(k)
    rows = []
    all_rows = np.ones(k.shape[0], dtype=bool)
    max_cells = int(cfg.evaluation.max_masked_fraction * valid.sum())
    variants = {m: [m] for m in dict.fromkeys(cfg.offline_methods + cfg.causal_methods)}
    variants["offline_hybrid"] = list(cfg.offline_methods)
    variants["causal_hybrid"] = list(cfg.causal_methods)
    for length in cfg.evaluation.mask_lengths_hours:
        blocks = sample_blocks(valid, length, cfg.evaluation.masks_per_length, max_cells, rng)
        if not blocks:
            continue
        masked = k.copy()
        cell_r = np.concatenate([np.arange(s, s + length) for _, s in blocks])
        cell_c = np.concatenate([np.full(length, c) for c, _ in blocks])
        pos_in_gap = np.concatenate([np.arange(1, length + 1) for _ in blocks])
        masked[cell_r, cell_c] = np.nan
        truth = k[cell_r, cell_c].astype("float64")
        model = fit_reconstruction(masked, slots, all_rows, neighbour_cols, cfg)
        methods = list(dict.fromkeys(cfg.offline_methods + cfg.causal_methods))
        est = {m: estimate(m, masked, slots, model, cfg) for m in methods}
        eligible = np.zeros(k.shape, dtype=bool)
        eligible[cell_r, cell_c] = True
        for name, prio in variants.items():
            filled, _ = fill(masked, eligible, prio, est, k_bounds)
            pred = filled[cell_r, cell_c].astype("float64")
            for scope, sel in (("all_positions", np.ones(len(truth), bool)),
                               ("first_hour", pos_in_gap == 1), ("last_hour", pos_in_gap == length)):
                rows.append(_scores(name, length, scope, len(blocks), truth[sel], pred[sel]))
    return pd.DataFrame(rows)


def _scores(method: str, length: int, scope: str, n_blocks: int, truth: np.ndarray, pred: np.ndarray) -> dict:
    ok = np.isfinite(pred)
    err = pred[ok] - truth[ok]
    return {"method": method, "gap_length_h": length, "scope": scope, "n_blocks": n_blocks,
            "n_cells": len(truth), "coverage": ok.mean() if len(truth) else np.nan,
            "mae": np.abs(err).mean() if len(err) else np.nan,
            "rmse": np.sqrt((err ** 2).mean()) if len(err) else np.nan,
            "bias": err.mean() if len(err) else np.nan}
