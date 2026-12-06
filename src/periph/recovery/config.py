"""Paramètres de l'étude de reconstruction hebdomadaire (modes rapide et complet).

Aucune valeur de production n'est lue ou modifiée ici : les seuils actuels du pipeline (couverture 0,90,
spatial 0,80, reconstruction ≤ 24 h) sont relus depuis la configuration du pipeline et servent seulement
de référence (politique P1).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

SPATIAL_WEIGHTINGS = ("uniform", "invdist", "rawcorr", "residcorr")
BEHAVIOUR_DISTANCES = ("euclid", "mae", "norm", "combo")


@dataclass
class RecoveryConfig:
    """Budget expérimental et grilles de méthodes. Toutes les valeurs sont surchargeables en CLI."""

    mode: str = "quick"
    seed: int = 42

    # --- périodes (années ISO) ; 2026 interdit
    dev_years: tuple[int, ...] = (2020, 2021, 2022, 2023)
    oos_years: tuple[int, ...] = (2024, 2025)

    # --- vérité terrain des masquages
    truth_min_segment_coverage: float = 0.97   # couverture cellulaire minimale du tronçon-semaine masqué
    truth_min_ring_coverage: float = 0.95      # idem pour le cercle-semaine (scénarios spatiaux, erreurs cercle)
    cases_per_scenario: int = 120              # cas par scénario (toutes périodes)
    oos_share: float = 0.4                     # part des cas tirés en 2024-2025

    # --- scénarios
    isolated_lengths_h: tuple[int, ...] = (1, 2, 3, 4, 6, 12, 24)
    dispersed_hours: tuple[int, ...] = (15, 20, 30, 40)
    dispersed_max_run_h: int = 3
    per_day_hours: tuple[int, int] = (3, 4)
    spatial_block_hours: tuple[int, ...] = (6, 24)
    spatial_group_size: int = 4                # tronçons voisins / éloignés masqués ensemble
    ring_major_share: float = 0.5              # « partie importante d'un cercle » : arc contigu
    pattern_coverage_range: tuple[float, float] = (0.30, 0.97)   # motifs réels réappliqués
    peak_hours: tuple[int, ...] = (7, 8, 9, 17, 18, 19)          # heures locales de début d'intervalle

    # --- cadres expérimentaux
    realtime_extra_days: int = 0               # temps réel : données disponibles jusqu'à fin de semaine + N jours
    pool_last_year: int = 2025                 # bornes des réservoirs KNN (jamais 2026)

    # --- méthodes horaires
    spatial_depths: tuple[int, ...] = (1, 2, 3, 4, 5)
    spatial_weightings: tuple[str, ...] = SPATIAL_WEIGHTINGS
    topcorr_ks: tuple[int, ...] = (3, 5)       # k voisins les plus corrélés (résidus) dans un rayon élargi
    topcorr_radius: int = 10
    min_fit_points: int = 500                  # points communs minimaux (coefficient, corrélation)
    profile_min_count: int = 8                 # effectif minimal d'une case du profil calendaire
    level_shrink_day_h: float = 6.0            # rétrécissement du rapport de niveau (heures équivalentes)
    level_shrink_week_h: float = 24.0
    level_ratio_bounds: tuple[float, float] = (0.3, 3.0)

    # --- méthodes journalières
    day_level_max_coverage: float = 0.5        # jour traité à la maille journalière si couverture < seuil
    day_available_min_coverage: float = 0.9    # jour « disponible » pour les distances et réservoirs
    chrono_windows_weeks: tuple[int | None, ...] = (2, 4, 8, 12, None)   # None : tout l'historique autorisé
    calendar_ks: tuple[int, ...] = (3, 5, 10)
    behaviour_ks: tuple[int, ...] = (1, 3, 5, 7, 10)
    behaviour_distances: tuple[str, ...] = BEHAVIOUR_DISTANCES
    behaviour_min_common_days: int = 4
    behaviour_top_n: int = 3                   # variantes M6 retenues après le criblage
    hybrid_window_weeks: int = 52
    hybrid_spatial_weight: float = 0.5
    partial_day_method: str = "auto"           # méthode horaire des jours partiellement manquants

    # --- criblage (étape 1, années de développement uniquement)
    screening_cases: int = 80

    # --- descripteurs, fiabilité, politiques
    reference_depth: int = 4                   # profondeur pour la disponibilité spatiale (D14)
    tolerances: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0, 1.5)
    policy_method: str = "auto"                # méthode adaptative évaluée en P2 / P3
    policy_quantile: float = 0.9               # erreur prévue = quantile de l'erreur absolue de la case
    policy_min_bin_cases: int = 20
    policy_min_coverage: float = 0.30          # garde-fou : couverture brute minimale d'une semaine récupérable
    policy_max_full_days: int = 3
    policy_allow_closure_weeks: bool = False
    p3_reference_tolerance: float = 0.5
    p3_min_weight: float = 0.1

    # --- sorties
    save_case_tables: bool = True              # tables détaillées (Parquet)
    use_cache: bool = True

    def fingerprint(self) -> str:
        payload = {k: v for k, v in dataclasses.asdict(self).items() if k not in ("use_cache",)}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


QUICK = dict(cases_per_scenario=60, screening_cases=40, isolated_lengths_h=(1, 3, 6, 24),
             dispersed_hours=(15, 30), spatial_block_hours=(24,), behaviour_ks=(1, 5, 10),
             spatial_depths=(1, 2, 4, 5), topcorr_ks=(5,), chrono_windows_weeks=(4, 12, None),
             calendar_ks=(5,), behaviour_top_n=2)
FULL = dict(cases_per_scenario=400, screening_cases=250)


def build_config(mode: str, overrides: dict[str, Any] | None = None) -> RecoveryConfig:
    """Configuration du mode demandé, surchargée champ par champ."""
    if mode not in ("quick", "full"):
        raise ValueError(f"Mode inconnu : {mode}")
    base = dict(QUICK if mode == "quick" else FULL)
    base.update(overrides or {})
    cfg = RecoveryConfig(mode=mode, **base)
    validate(cfg)
    return cfg


def validate(cfg: RecoveryConfig) -> None:
    years = set(cfg.dev_years) | set(cfg.oos_years)
    if any(y >= 2026 for y in years) or cfg.pool_last_year >= 2026:
        raise ValueError("2026 est réservé au backtest final (D11) : aucune année >= 2026 autorisée")
    if set(cfg.dev_years) & set(cfg.oos_years):
        raise ValueError("Années de développement et hors échantillon disjointes exigées")
    if max(cfg.dev_years) >= min(cfg.oos_years):
        raise ValueError("Les années hors échantillon doivent suivre les années de développement")
    unknown = set(cfg.spatial_weightings) - set(SPATIAL_WEIGHTINGS)
    unknown |= set(cfg.behaviour_distances) - set(BEHAVIOUR_DISTANCES)
    if unknown:
        raise ValueError(f"Variantes inconnues : {sorted(unknown)}")
    if max(cfg.spatial_depths) > cfg.topcorr_radius:
        raise ValueError("topcorr_radius doit couvrir la plus grande profondeur testée")


def parse_override(item: str) -> tuple[str, Any]:
    """« cle=valeur » : la valeur est lue en JSON si possible (listes -> tuples), sinon en texte."""
    if "=" not in item:
        raise ValueError(f"Surcharge invalide (cle=valeur attendu) : {item}")
    key, raw = item.split("=", 1)
    key = key.strip()
    if key not in {f.name for f in dataclasses.fields(RecoveryConfig)}:
        raise ValueError(f"Paramètre inconnu : {key}")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    if isinstance(value, list):
        value = tuple(value)
    return key, value
