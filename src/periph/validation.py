"""Contrôles de schéma et d'intégrité des tables échangées entre étapes.

Chaque contrôle lève `DataValidationError` avec un message explicite : le pipeline ne poursuit
jamais silencieusement sur une table incohérente.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd


class DataValidationError(ValueError):
    """Table non conforme au contrat attendu."""


def require_columns(df: pd.DataFrame, columns: Iterable[str], table: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise DataValidationError(f"{table} : colonnes manquantes {missing}")


def require_dtypes(df: pd.DataFrame, kinds: Mapping[str, str], table: str) -> None:
    """Vérifie la famille de type de colonnes (`kinds` : colonne -> 'i', 'f', 'b', 'M', 'O' ...)."""
    bad = {}
    for col, kind in kinds.items():
        actual = df[col].dtype
        ok = (kind == "M" and pd.api.types.is_datetime64_any_dtype(actual)) or \
             (kind == "category" and isinstance(actual, pd.CategoricalDtype)) or \
             (kind not in {"M", "category"} and getattr(actual, "kind", None) == kind)
        if not ok:
            bad[col] = str(actual)
    if bad:
        raise DataValidationError(f"{table} : types inattendus {bad}")


def require_unique(df: pd.DataFrame, keys: list[str], table: str) -> None:
    dup = df.duplicated(keys)
    if dup.any():
        example = df.loc[dup, keys].head(3).to_dict("records")
        raise DataValidationError(f"{table} : {int(dup.sum())} clés dupliquées sur {keys}, ex. {example}")


def require_finite(df: pd.DataFrame, columns: Iterable[str], table: str) -> None:
    """Aucune valeur infinie (les NaN restent autorisés : ils signifient « inconnu »)."""
    bad = {c: int(np.isinf(df[c].to_numpy(dtype="float64", na_value=np.nan)).sum()) for c in columns}
    bad = {c: n for c, n in bad.items() if n}
    if bad:
        raise DataValidationError(f"{table} : valeurs infinies {bad}")


def require_no_missing(df: pd.DataFrame, columns: Iterable[str], table: str) -> None:
    bad = {c: int(df[c].isna().sum()) for c in columns}
    bad = {c: n for c, n in bad.items() if n}
    if bad:
        raise DataValidationError(f"{table} : valeurs manquantes interdites {bad}")


def require_sorted(df: pd.DataFrame, keys: list[str], table: str) -> None:
    if not df.sort_values(keys, kind="stable").index.equals(df.index):
        raise DataValidationError(f"{table} : lignes non triées selon {keys}")


def require_range(df: pd.DataFrame, column: str, low: float | None, high: float | None, table: str) -> None:
    s = df[column].dropna()
    n_low = int((s < low).sum()) if low is not None else 0
    n_high = int((s > high).sum()) if high is not None else 0
    if n_low or n_high:
        raise DataValidationError(f"{table} : {column} hors bornes [{low}, {high}] ({n_low} sous, {n_high} au-dessus)")
