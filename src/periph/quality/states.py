"""Codes d'état d'une cellule (tronçon, heure) et motifs d'exclusion des lignes sources.

Partagés par le nettoyage, le panel, la reconstruction et la construction des datasets.
"""
from __future__ import annotations

from enum import IntEnum, StrEnum


class ObsState(IntEnum):
    """État d'une cellule du panel. Seul VALID fournit une valeur de k utilisable."""

    VALID = 0          # tronçon ouvert, k présent et dans les bornes (k = 0 est valide)
    K_MISSING = 1      # ligne présente, tronçon ouvert, k vide
    CLOSED = 2         # tronçon barré : pas de trafic, ce n'est ni un manquant ni un trafic fluide
    INVALID = 3        # etat_barre invalide ou inconnu
    OUT_OF_RANGE = 4   # k hors des bornes physiques
    ABSENT = 5         # aucune ligne source pour cette heure (ou ligne exclue)


class ExclusionReason(StrEnum):
    """Motif de retrait d'une ligne source avant constitution du panel."""

    UNPARSEABLE_TIMESTAMP = "unparseable_timestamp"
    DST_NONEXISTENT = "dst_nonexistent_local_time"
    DST_AMBIGUOUS = "dst_ambiguous_local_time"
    INVALID_SEGMENT_ID = "invalid_segment_id"
    DUPLICATE_IDENTICAL = "duplicate_identical_extra_copy"
    DUPLICATE_CONTRADICTORY = "duplicate_contradictory"
    RESERVED_BACKTEST = "reserved_backtest_period"
    OUTSIDE_STUDY_PERIOD = "outside_study_period"
    NOT_IN_TOPOLOGY = "segment_not_in_topology"


class ValueSource(IntEnum):
    """Origine de la valeur de k utilisée dans une série (observée ou reconstruite)."""

    MISSING = -1
    OBSERVED = 0
    NEIGHBOUR_RESIDUAL = 1
    RESIDUAL_INTERPOLATION = 2
    PROFILE_CONTEXT = 3


METHOD_SOURCES = {
    "neighbour_residual": ValueSource.NEIGHBOUR_RESIDUAL,
    "residual_interpolation": ValueSource.RESIDUAL_INTERPOLATION,
    "profile_context": ValueSource.PROFILE_CONTEXT,
}
CAUSAL_METHODS = frozenset({"neighbour_residual", "profile_context"})
