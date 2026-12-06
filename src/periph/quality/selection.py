"""Sélection des tronçons cibles du modèle.

La sélection ne supprime rien : elle produit une table (tronçon, couverture, retenu, motif). Les tronçons
non retenus restent dans le panel et peuvent servir d'entrées spatiales ; ils ne sont simplement pas
prévus ni évalués. La couverture est mesurée sur la seule période de préparation (avant la première
période de validation), jamais sur 2026.

Critère : `valid_coverage = n_valid / n_hours >= selection.min_valid_coverage`, où `n_hours` = heures
attendues de la période de préparation (fermetures et heures sans ligne comprises au dénominateur) et
`n_valid` = observations réelles valides (ouvert, k numérique dans les bornes). Les valeurs reconstruites
n'entrent jamais au numérateur. Motifs : `coverage_ok`, `coverage_below_threshold`,
`no_valid_in_fit_period` (lignes présentes mais aucune valide), `never_observed_in_fit_period` (aucune ligne).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from periph.config import SelectionConfig
from periph.validation import DataValidationError


def read_segments_file(path: Path) -> set[int]:
    """Liste explicite d'iu_ac (une colonne `iu_ac`, ou un identifiant par ligne)."""
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    col = "iu_ac" if "iu_ac" in df.columns else df.columns[0]
    ids = pd.to_numeric(df[col].str.strip(), errors="coerce")
    if ids.isna().any():
        raise DataValidationError(f"{path.name} : identifiants non numériques")
    return set(ids.astype(np.int64))


def select_segments(coverage: pd.DataFrame, segments_info: pd.DataFrame, cfg: SelectionConfig) -> pd.DataFrame:
    """Table de sélection : couverture sur la période de préparation, décision et motif."""
    table = segments_info.merge(coverage, on="iu_ac", how="left", validate="one_to_one")
    if cfg.segments_file is not None:
        explicit = read_segments_file(cfg.segments_file)
        unknown = explicit - set(table["iu_ac"])
        if unknown:
            raise DataValidationError(f"segments_file : iu_ac absents de la topologie {sorted(unknown)}")
        table["selected"] = table["iu_ac"].isin(explicit)
        table["reason"] = np.where(table["selected"], "explicit_list", "not_in_explicit_list")
        return table
    cov = table["valid_coverage"].fillna(0.0)
    present = table["n_present"].fillna(0) if "n_present" in table else pd.Series(np.nan, index=table.index)
    table["selected"] = cov >= cfg.min_valid_coverage
    table["reason"] = np.select(
        [table["selected"], (cov == 0) & (present == 0), cov == 0],
        ["coverage_ok", "never_observed_in_fit_period", "no_valid_in_fit_period"],
        default="coverage_below_threshold")
    return table
