"""Validation chronologique des modèles et calcul des erreurs détaillées.

Pour chaque pli : entraînement sur les cibles de [train_start, train_end), prévision des cibles de
[valid_start, valid_end). Les cibles reconstruites sont exclues de la validation ; elles ne sont
utilisées à l'entraînement que si `dataset.train_on_reconstructed_targets` est vrai. Les prévisions
individuelles sont conservées pour analyser les erreurs sans réentraîner.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from periph.config import EvaluationConfig, ModelSpec
from periph.evaluation.metrics import congestion_class, metrics_table, skill_vs_reference
from periph.modeling.dataset import TARGET_COLUMN
from periph.modeling.splits import LeakageError, TimeFold, fold_masks
from periph.models import create_model

log = logging.getLogger(__name__)

PREDICTION_COLUMNS = ["scenario", "fold", "model", "iu_ac", "direction", "target_ts_utc", "horizon_h",
                      "hour_local", "dow_local", "y_true", "y_pred"]


def run_folds(frame: pd.DataFrame, features: list[str], folds: list[TimeFold], specs: list[ModelSpec],
              train_on_reconstructed: bool, seed: int) -> pd.DataFrame:
    """Prévisions de chaque modèle actif sur chaque pli (format long)."""
    out = []
    observed = frame["target_is_observed"].to_numpy(bool)
    for fold in folds:
        train_mask, valid_mask = fold_masks(frame["target_ts_utc"], fold)
        if not train_on_reconstructed:
            train_mask &= observed
        valid_mask &= observed
        train, valid = frame.loc[train_mask], frame.loc[valid_mask]
        if len(train) and train["target_ts_utc"].max() >= fold.valid_start:
            raise LeakageError(f"Pli {fold.name} : cible d'entraînement postérieure au début de validation")
        log.info("Pli %s : %s lignes d'entraînement, %s de validation", fold.name, f"{len(train):,}", f"{len(valid):,}")
        if train.empty or valid.empty:
            log.warning("Pli %s ignoré : entraînement ou validation vide", fold.name)
            continue
        for spec in specs:
            if not spec.enabled:
                continue
            t0 = time.perf_counter()
            model = create_model(spec, seed=seed).fit(train, features, TARGET_COLUMN)
            y_pred = np.asarray(model.predict(valid), dtype="float64")
            log.info("  %s : %.1f s", spec.name, time.perf_counter() - t0)
            out.append(pd.DataFrame({
                "scenario": valid["scenario"].to_numpy(), "fold": fold.name, "model": spec.name,
                "iu_ac": valid["iu_ac"].to_numpy(), "direction": valid["direction"].to_numpy(),
                "target_ts_utc": valid["target_ts_utc"].to_numpy(), "horizon_h": valid["horizon_h"].to_numpy(),
                "hour_local": valid["hour_local"].to_numpy(), "dow_local": valid["dow_local"].to_numpy(),
                "y_true": valid[TARGET_COLUMN].to_numpy(dtype="float64"), "y_pred": y_pred.astype(np.float32),
            }))
    if not out:
        return pd.DataFrame(columns=PREDICTION_COLUMNS)
    pred = pd.concat(out, ignore_index=True)
    for c in ("scenario", "fold", "model", "direction"):
        pred[c] = pred[c].astype("category")
    return pred


def mark_common_set(pred: pd.DataFrame) -> pd.DataFrame:
    """`in_common_set` : ligne prévue (valeur finie) par TOUS les modèles du même pli et scénario."""
    key = ["scenario", "fold", "iu_ac", "target_ts_utc"]
    ok = pred.assign(_ok=np.isfinite(pred["y_pred"].to_numpy()))
    n_models = ok.groupby(["scenario", "fold"], observed=True)["model"].transform("nunique")
    n_ok = ok.groupby(key, observed=True)["_ok"].transform("sum")
    pred = pred.copy()
    pred["in_common_set"] = (n_ok == n_models).to_numpy()
    return pred


def evaluate_predictions(pred: pd.DataFrame, cfg: EvaluationConfig) -> dict[str, pd.DataFrame]:
    """Tables de métriques : globale, par dimension, couverture, gain vs référence."""
    pred = pred.copy()
    pred["congestion_class"] = congestion_class(pred["y_true"].to_numpy(), cfg.congestion_bins, cfg.congestion_labels)
    base = ["scenario", "fold", "model"]
    common = pred[pred["in_common_set"]]
    tables = {"overall": metrics_table(common, base, cfg.metrics)}
    tables["overall"] = skill_vs_reference(tables["overall"], ["scenario", "fold"], cfg.reference_model)
    coverage = (pred.assign(predicted=np.isfinite(pred["y_pred"].to_numpy()))
                .groupby(base, observed=True)["predicted"].agg(n_rows="size", coverage="mean").reset_index())
    tables["coverage"] = coverage
    for dim in cfg.breakdowns:
        tables[f"by_{dim}"] = metrics_table(common, base + [dim], cfg.metrics)
    return tables
