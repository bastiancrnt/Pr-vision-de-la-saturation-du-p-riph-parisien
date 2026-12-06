"""Gestion des versions de prévision : stockage Parquet en ajout seul et requêtes (D22).

Chaque ligne est une prévision identifiée par stratégie, méthode, approche spatiale, unité, cible,
granularités et instant d'émission. Une émission est écrite dans un fichier qui lui est propre
(`<racine>/strategy=<A|B|C>/<approche>/<identifiant d'émission>.parquet`) ; un fichier existant
n'est jamais réécrit (`FileExistsError`) : la prévision initiale et toutes les révisions restent consultables.

Les granularités journalière et horaire se déduisent exactement de la version hebdomadaire et des facteurs
de forme figés de l'année (`profile_version`) ; elles peuvent être matérialisées avec la même structure.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

KEY_COLUMNS = ["strategy", "method", "approach", "unit_id", "temporal_granularity", "target_start",
               "issue_time_utc"]
FORECAST_COLUMNS = [
    "forecast_id", "strategy", "method", "base_method", "approach", "spatial_granularity", "unit_id", "direction",
    "temporal_granularity", "target_iso_year", "target_iso_week", "target_start", "issue_id", "issue_kind",
    "issue_sequence", "issue_time_utc", "issue_time_local", "data_cutoff_utc", "horizon_weeks", "lead_days",
    "value", "n_comparison_weeks", "model_version", "trained_cutoff_utc", "config_version", "profile_version",
    "run_id",
]


class ForecastStoreError(RuntimeError):
    """Écriture refusée (version existante, schéma incomplet, clé dupliquée)."""


def forecast_ids(frame: pd.DataFrame) -> np.ndarray:
    """Identifiant stable (hachage déterministe de la clé de la prévision, 16 caractères hexadécimaux)."""
    h = pd.util.hash_pandas_object(frame[KEY_COLUMNS].astype(str), index=False).to_numpy(np.uint64)
    return np.char.mod("%016x", h)


class ForecastStore:
    """Dossier de prévisions versionnées (ajout seul)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def batch_path(self, strategy: str, approach: str, issue_id: str) -> Path:
        return self.root / f"strategy={strategy}" / approach / f"{issue_id.replace(':', '')}.parquet"

    def write(self, frame: pd.DataFrame) -> list[Path]:
        """Écrit chaque (stratégie, approche, émission) dans un fichier neuf (toutes méthodes de l'émission)."""
        missing = [c for c in FORECAST_COLUMNS if c not in frame.columns and c != "forecast_id"]
        if missing:
            raise ForecastStoreError(f"Colonnes manquantes : {missing}")
        frame = frame.copy()
        frame["forecast_id"] = forecast_ids(frame)
        if frame["forecast_id"].duplicated().any():
            raise ForecastStoreError("Clés de prévision dupliquées dans le lot")
        paths = []
        for (strategy, approach, issue_id), g in frame.groupby(["strategy", "approach", "issue_id"], sort=False,
                                                               observed=True):
            path = self.batch_path(str(strategy), str(approach), str(issue_id))
            if path.exists():
                raise ForecastStoreError(f"Version déjà enregistrée, écrasement refusé : {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            g[FORECAST_COLUMNS].to_parquet(tmp, index=False, compression="zstd")
            tmp.replace(path)
            paths.append(path)
        return paths

    def read(self, strategies: list[str] | None = None, approach: str | None = None) -> pd.DataFrame:
        """Toutes les versions (filtrables par stratégie et approche)."""
        files = sorted(self.root.glob("strategy=*/*/*.parquet"))
        if strategies is not None:
            files = [f for f in files if f.parent.parent.name.split("=", 1)[1] in strategies]
        if approach is not None:
            files = [f for f in files if f.parent.name == approach]
        if not files:
            return pd.DataFrame(columns=FORECAST_COLUMNS)
        return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


# --------------------------------------------------------------------------- requêtes
TARGET_KEY = ["approach", "unit_id", "temporal_granularity", "target_start"]
SERIES_KEY = ["strategy", "method"] + TARGET_KEY


def initial_forecasts(df: pd.DataFrame) -> pd.DataFrame:
    """Prévision annuelle initiale (stratégie A)."""
    return df[df["strategy"] == "A"]


def latest_as_of(df: pd.DataFrame, as_of_utc: pd.Timestamp) -> pd.DataFrame:
    """Dernière version émise au plus tard à `as_of_utc`, pour chaque série et cible."""
    sub = df[pd.to_datetime(df["issue_time_utc"], utc=True) <= as_of_utc]
    return sub.sort_values("issue_time_utc").groupby(SERIES_KEY, observed=True).tail(1)


def latest(df: pd.DataFrame) -> pd.DataFrame:
    """Version la plus récente de chaque série et cible."""
    return df.sort_values("issue_time_utc").groupby(SERIES_KEY, observed=True).tail(1)


def at_horizon(df: pd.DataFrame, horizon_weeks: int) -> pd.DataFrame:
    """Versions émises `horizon_weeks` semaines avant la cible (A : sa version unique, quel que soit l'horizon)."""
    return df[(df["horizon_weeks"] == horizon_weeks) | (df["strategy"] == "A")]


def versions_for_target(df: pd.DataFrame, unit_id: str, target_start: pd.Timestamp,
                        approach: str | None = None) -> pd.DataFrame:
    """Toutes les versions (A, B, C) d'une cible, dans l'ordre d'émission."""
    m = (df["unit_id"] == str(unit_id)) & (pd.to_datetime(df["target_start"]) == pd.Timestamp(target_start))
    if approach is not None:
        m &= df["approach"] == approach
    return df[m].sort_values(["issue_time_utc", "strategy", "method"])


def attach_actuals(df: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    """Joint le réel observé (colonnes `actual`, `matched_factor`, `pair_ok`) et la prévision comparable."""
    cols = ["approach", "unit_id", "target_start", "actual", "matched_factor", "pair_ok"]
    out = df.merge(actuals[cols], on=["approach", "unit_id", "target_start"], how="left")
    out["value_matched"] = out["value"] * out["matched_factor"]
    return out
