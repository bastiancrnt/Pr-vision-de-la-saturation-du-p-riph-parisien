"""Description des variables produites : famille, signification et disponibilité temporelle.

Le catalogue est exporté avec chaque dataset (feature_catalog.csv) et sert aux contrôles de fuite :
une variable `observed_at_anchor` ne peut utiliser aucune donnée postérieure à l'instant d'ancrage
(dernière heure observée disponible à l'émission de la prévision).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum

import pandas as pd


class Availability(StrEnum):
    OBSERVED_AT_ANCHOR = "observed_at_anchor"        # mesures connues à l'émission (<= ancre)
    KNOWN_IN_ADVANCE = "known_in_advance"            # calendrier : connu pour toute date future
    STATIC = "static"                                # attribut fixe du tronçon
    FITTED_ON_PREPARATION = "fitted_on_preparation"  # paramètre appris sur la période de préparation


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    family: str                  # temporal | spatial | calendar | static | profile
    availability: Availability
    description: str
    max_offset_from_anchor_h: int | None = None  # décalage de la donnée la plus récente utilisée (<= 0)
    lookback_h: int = 0          # profondeur d'historique : lignes a - lookback_h .. a suffisent au calcul


def catalog_frame(specs: list[FeatureSpec]) -> pd.DataFrame:
    return pd.DataFrame([{**asdict(s), "availability": str(s.availability)} for s in specs])


def check_catalog(specs: list[FeatureSpec]) -> None:
    """Aucune variable observée ne peut dépasser l'ancre ; noms uniques."""
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError("Catalogue : noms de variables dupliqués")
    if any(s.lookback_h < 0 for s in specs):
        raise ValueError("Catalogue : profondeur d'historique négative")
    for s in specs:
        if s.availability == Availability.OBSERVED_AT_ANCHOR and (
                s.max_offset_from_anchor_h is None or s.max_offset_from_anchor_h > 0):
            raise ValueError(f"Variable {s.name} : utilise des données postérieures à l'ancre")
