"""Configuration centralisée du projet.

Deux usages coexistent :

1. Le pipeline de prévision lit `configs/default.yaml` (ou un autre fichier) via `load_settings`, qui
   renvoie des dataclasses typées et validées. Les valeurs métier vivent dans le YAML, pas dans le code.
2. Les scripts d'analyse historiques (`analyse_statistique.py`, `analyse_correlations_spatiales.py`)
   importent les constantes en fin de module (DECISIONS.md D7, D9, D10). Elles sont conservées à l'identique.

Choix du YAML : lisible et commentable par un non-développeur, hiérarchique, versionnable et copiable tel
quel dans le dossier d'une exécution ; la validation stricte (clés inconnues refusées, types convertis) est
assurée ici, ce qui évite les fautes de frappe silencieuses d'un simple dictionnaire.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


class ConfigError(ValueError):
    """Configuration invalide ou incohérente."""


# --------------------------------------------------------------------------- sections
@dataclass(frozen=True)
class ProjectConfig:
    random_seed: int = 42


@dataclass(frozen=True)
class PathsConfig:
    raw_observations: Path
    arcs: Path
    vacations: Path
    processed_dir: Path
    runs_dir: Path
    holidays_reference: Path | None = None
    backtest_observations: Path | None = None


@dataclass(frozen=True)
class TimeConfig:
    source_timezone: str = "Europe/Paris"
    timestamp_convention: str = "interval_end"
    dst_ambiguous_policy: str = "drop"


@dataclass(frozen=True)
class PeriodsConfig:
    development_start: dt.date
    development_end: dt.date
    backtest_start: dt.date
    backtest_end: dt.date
    backtest_enabled: bool = False


@dataclass(frozen=True)
class PerimeterConfig:
    direction_prefixes: dict[str, str]


@dataclass(frozen=True)
class QualityConfig:
    etat_barre_open: int = 1
    etat_barre_closed: int = 2
    etat_barre_invalid: int = 3
    k_min: float = 0.0
    k_max: float = 100.0
    q_min: float = 0.0
    dedup_value_columns: list[str] = field(default_factory=lambda: ["k", "q", "etat_barre"])


@dataclass(frozen=True)
class TopologyConfig:
    require_closed_rings: bool = True


@dataclass(frozen=True)
class SelectionConfig:
    min_valid_coverage: float = 0.8
    segments_file: Path | None = None


@dataclass(frozen=True)
class GapsConfig:
    short_max_hours: int = 3
    medium_max_hours: int = 72


@dataclass(frozen=True)
class ReconstructionEvaluationConfig:
    mask_lengths_hours: list[int] = field(default_factory=lambda: [1, 3, 6])
    masks_per_length: int = 1000
    max_masked_fraction: float = 0.02


@dataclass(frozen=True)
class ReconstructionConfig:
    enabled: bool = True
    max_gap_hours: int = 24          # durée maximale reconstruite (hors ligne : durée totale ; causal : ancienneté)
    offline_methods: list[str] = field(default_factory=list)
    causal_methods: list[str] = field(default_factory=list)
    neighbour_max_distance: int = 2
    min_fit_points: int = 500
    context_hours: int = 3
    context_decay_hours: float = 6.0
    evaluation: ReconstructionEvaluationConfig = field(default_factory=ReconstructionEvaluationConfig)


@dataclass(frozen=True)
class CorrelationConfig:
    min_common_hours: int = 500
    lags_hours: list[int] = field(default_factory=lambda: [-3, -2, -1, 0, 1, 2, 3])
    max_distance: int = 10
    suggestion_min_residual_corr: float = 0.5


@dataclass(frozen=True)
class SpatialConfig:
    max_neighbour_distance: int = 3
    neighbour_lags_hours: list[int] = field(default_factory=lambda: [0])
    ring_aggregates: bool = True
    congestion_threshold: float = 30.0
    correlation: CorrelationConfig = field(default_factory=CorrelationConfig)


@dataclass(frozen=True)
class TemporalConfig:
    anchor_lags_hours: list[int] = field(default_factory=lambda: [0])
    seasonal_periods_hours: list[int] = field(default_factory=lambda: [24, 168])
    rolling_windows_hours: list[int] = field(default_factory=lambda: [24])
    rolling_statistics: list[str] = field(default_factory=lambda: ["mean"])
    change_lags_hours: list[int] = field(default_factory=list)
    include_profile: bool = True


@dataclass(frozen=True)
class CalendarConfig:
    back_to_school_days_before: int = 1
    holiday_source: str = "computed"


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    kind: str                       # rolling | daily
    horizon_hours: int | None = None
    issue_hour_local: int = 0
    issue_day_offset: int = 0
    latency_hours: int = 0


@dataclass(frozen=True)
class FoldConfig:
    name: str
    train_start: dt.date
    train_end: dt.date
    valid_end: dt.date


@dataclass(frozen=True)
class SplitsConfig:
    folds: list[FoldConfig]
    gap_hours: int = 0


@dataclass(frozen=True)
class TrainingConfig:
    """Restrictions de l'entraînement des modèles, sans effet sur la préparation (sélection, profils,
    reconstruction) ni sur les datasets : sert à comparer des historiques d'entraînement à jeu d'évaluation égal."""
    start_date: dt.date | None = None   # plancher des cibles d'entraînement de chaque pli (date locale incluse)


@dataclass(frozen=True)
class DatasetConfig:
    input_series: str = "causal"
    train_on_reconstructed_targets: bool = False
    scenarios: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: str
    enabled: bool = True
    grouping: str = "global"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvaluationConfig:
    metrics: list[str] = field(default_factory=lambda: ["mae", "rmse", "bias", "r2"])
    breakdowns: list[str] = field(default_factory=list)
    congestion_bins: list[float] = field(default_factory=lambda: [0.0, 15.0, 30.0, 50.0, 100.0])
    congestion_labels: list[str] = field(default_factory=lambda: ["fluide", "pre_sature", "sature", "bloque"])
    reference_model: str = "persistence"
    save_predictions: bool = True
    save_models: bool = False


# --------------------------------------------------------------------------- prévision hebdomadaire (D18-D21)
@dataclass(frozen=True)
class WeeklyCoverageConfig:
    min_spatial_coverage: float = 0.80      # heure « réseau valide » d'un cercle : part de tronçons observés
    min_week_coverage: float = 0.90         # semaine utilisable (entraînement, comparaisons)
    min_day_coverage: float = 0.90          # journée utilisable (coefficients journaliers, parts spatiales)
    min_profile_day_coverage: float = 0.95  # journée utilisable pour les profils horaires
    min_pair_coverage: float = 0.90         # semaine utilisable pour comparer réel et prévision (B, C, évaluation)


@dataclass(frozen=True)
class IssuanceConfig:
    weekday: int = 0                        # jour d'émission hebdomadaire (0 = lundi)
    hour_local: int = 6                     # heure locale d'émission
    data_latency_days: int = 1              # 1 : données disponibles jusqu'à la veille incluse (J-1, à vérifier)
    publication_hour_local: int = 0         # heure de publication du lot ; émission plus tôt -> un jour de moins
    annual_issue_offset_days: int = -1      # prévision initiale : jours relatifs au lundi de la semaine ISO 1
    revision_horizon_weeks: int | None = None   # None : toute la partie restante de l'année


@dataclass(frozen=True)
class WeeklyMethodSpec:
    name: str
    kind: str                               # historical_mean | same_week | weekly_regression
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AnnualConfig:
    methods: list[WeeklyMethodSpec] = field(default_factory=list)
    reference_method: str = ""              # référence annuelle (gains relatifs, base de la stratégie B)


@dataclass(frozen=True)
class CorrectionConfig:
    base_method: str = ""                   # méthode A corrigée
    variants: list[dict[str, Any]] = field(default_factory=list)   # listes développées en produit cartésien


@dataclass(frozen=True)
class RollingMethodSpec:
    name: str
    base_method: str                        # méthode A (weekly_regression) dont la spécification est réutilisée
    anomaly_window_weeks: int = 0           # 0 : pas de persistance de l'anomalie récente
    anomaly_half_life_weeks: float | None = None   # décroissance de l'anomalie avec l'horizon (None : constante)


@dataclass(frozen=True)
class RollingConfig:
    retrain_every_weeks: int = 4            # fréquence de réentraînement (les variables sont actualisées chaque semaine)
    methods: list[RollingMethodSpec] = field(default_factory=list)


@dataclass(frozen=True)
class HierarchyConfig:
    levels: list[list[str]] = field(default_factory=list)   # du plus spécifique au plus général
    min_count: int = 4
    aggregate: str = "mean"                 # mean | median


@dataclass(frozen=True)
class DisaggregationConfig:
    daily: HierarchyConfig = field(default_factory=HierarchyConfig)
    hourly: HierarchyConfig = field(default_factory=HierarchyConfig)
    spatial: HierarchyConfig = field(default_factory=HierarchyConfig)
    clip_to_bounds: bool = True


@dataclass(frozen=True)
class WeeklyEvaluationConfig:
    cell_horizons_weeks: list[int] = field(default_factory=lambda: [1, 4, 13])


# --------------------------------------------------------------------------- politique adaptative (D23-D26)
@dataclass(frozen=True)
class AdaptiveCoverageConfig:
    """Admissibilité des journées et semaines (observations réelles uniquement, D23)."""
    min_observed_hours_per_day: float = 19.0     # heures réellement observées (ou équivalentes pour un cercle)
    dst_day_threshold: str = "proportional"      # proportional : seuil x heures du jour / 24 | absolute
    min_sufficient_days_per_week: int = 4        # journées suffisamment renseignées pour une semaine admissible
    ring_hours: str = "equivalent"               # equivalent : somme des parts de tronçons observés | binary
    spatial_filter_min_share: float | None = None   # None : aucun filtre spatial horaire (réactivable)


@dataclass(frozen=True)
class SpatialRecoveryConfig:
    depth: int = 5                               # voisins amont/aval de même anneau (distance topologique)
    weighting: str = "invdist"                   # uniform | invdist | rawcorr | residcorr
    min_available_neighbours: int = 1            # voisins observés à la même heure exigés
    min_fit_points: int = 500                    # points communs minimaux pour un coefficient de voisinage


@dataclass(frozen=True)
class CalendarProfileConfig:
    features: list[str] = field(default_factory=lambda: ["day_type", "vacation", "season"])  # repli : on retire la dernière
    level_adjustment: str = "week"               # week | day | none : ajustement au niveau observé
    min_count: int = 8                           # effectif minimal d'une case du profil
    shrink_day_hours: float = 6.0                # rétrécissement du rapport de niveau (heures équivalentes)
    shrink_week_hours: float = 24.0
    ratio_bounds: list[float] = field(default_factory=lambda: [0.3, 3.0])


@dataclass(frozen=True)
class DailyDirectConfig:
    enabled: bool = True                         # moyenne journalière reconstruite directement
    max_observed_share: float = 0.5              # journée traitée à la maille journalière si part observée < seuil
    methods: list[str] = field(default_factory=lambda: ["knn", "calendar_coefficient"])   # ordre de priorité
    day_available_min_coverage: float = 0.9      # jour « disponible » pour distances KNN et niveaux (étude)


@dataclass(frozen=True)
class KnnConfig:
    k: int = 5                                   # semaines voisines
    window_weeks: int | None = 12                # fenêtre de recherche (semaines passées) ; None : tout le passé
    distance: str = "mae"                        # euclid | mae | norm | combo
    weighting: str = "weighted"                  # simple | weighted (inverse de la distance)
    min_common_days: int = 4                     # journées communes disponibles minimales
    calendar_filter: bool = True                 # même type de jour et même statut de vacances
    adjust_level: bool = True                    # niveau corrigé par le rapport des jours communs
    spatial_blend_weight: float = 0.5            # poids de l'estimation spatiale journalière (0 : aucun)


@dataclass(frozen=True)
class AdaptiveReconstructionConfig:
    """Reconstruction des semaines admissibles (méthodes de `periph.recovery`, D24)."""
    enabled: bool = True
    fit_end: dt.date | None = None               # fin (exclue) de l'ajustement ; None : 1re prévision initiale
    hourly_methods: list[str] = field(default_factory=lambda: ["interpolation", "spatial", "calendar_profile"])
    max_gap_hours: dict[str, Any] = field(default_factory=lambda: {"interpolation": 6})   # null : sans limite
    spatial: SpatialRecoveryConfig = field(default_factory=SpatialRecoveryConfig)
    calendar_profile: CalendarProfileConfig = field(default_factory=CalendarProfileConfig)
    daily_direct: DailyDirectConfig = field(default_factory=DailyDirectConfig)
    knn: KnnConfig = field(default_factory=KnnConfig)
    weekly_direct: bool = True                   # niveau hebdomadaire direct calculé (estimateur alternatif)
    allow_full_day_reconstruction: bool = True
    allow_full_week_reconstruction: bool = False  # interdit (refusé à la validation)


@dataclass(frozen=True)
class ErrorFilterConfig:
    enabled: bool = True
    tolerance: float = 0.5                       # points de k (erreur hebdomadaire estimée maximale)


@dataclass(frozen=True)
class WeightingConfig:
    enabled: bool = False
    function: str = "inverse_ratio"              # w = clip(reference_tolerance / erreur estimée, min_weight, 1)
    reference_tolerance: float = 0.5
    min_weight: float = 0.1


@dataclass(frozen=True)
class GuardsConfig:
    max_full_missing_days: int | None = 3        # journées sans aucune observation
    min_raw_coverage: float = 0.30               # cellules observées / attendues
    min_residual_coverage: float = 0.0           # après reconstruction (0 : publiée, non bloquante)
    exclude_weeks_with_closures: bool = False


@dataclass(frozen=True)
class ReliabilityConfig:
    """Erreur hebdomadaire estimée, filtre, pondération et garde-fous (D25)."""
    quantile: float = 0.9                        # quantile de l'erreur absolue estimée
    cell_rmse: dict[str, Any] = field(default_factory=lambda: {"interpolation": 5.2, "spatial": 3.2,
                                                               "calendar_profile": 5.1})
    day_rmse: dict[str, Any] = field(default_factory=lambda: {"knn": 1.94, "calendar_coefficient": 2.49})
    error_filter: ErrorFilterConfig = field(default_factory=ErrorFilterConfig)
    weighting: WeightingConfig = field(default_factory=WeightingConfig)
    guards: GuardsConfig = field(default_factory=GuardsConfig)


@dataclass(frozen=True)
class UsageConfig:
    """Usage des valeurs reconstruites par composante (D26) ; le niveau hebdomadaire : `target_series`."""
    corrections: str = "observed_matched"        # B et C : observed_matched | adaptive
    disaggregation: str = "observed"             # coefficients journaliers, profils, parts : observed
    evaluation: str = "observed"                 # vérité terrain : observed (seule valeur admise)


@dataclass(frozen=True)
class WeeklyForecastConfig:
    enabled: bool = False
    validation_years: list[int] = field(default_factory=list)   # années ISO simulées (développement uniquement)
    history_start: dt.date | None = None    # début de l'historique utilisé (None : début du développement)
    spatial_approaches: list[str] = field(default_factory=lambda: ["ring", "segment"])
    coverage_policy: str = "adaptive"       # legacy (D19) | adaptive (D23)
    target_series: str = "adaptive"         # observed | with_reconstructed | adaptive | adaptive_weekly_direct
    min_history_weeks: int = 26             # semaines utilisables minimales pour ajuster une unité
    coverage: WeeklyCoverageConfig = field(default_factory=WeeklyCoverageConfig)
    adaptive_coverage: AdaptiveCoverageConfig = field(default_factory=AdaptiveCoverageConfig)
    adaptive_reconstruction: AdaptiveReconstructionConfig = field(default_factory=AdaptiveReconstructionConfig)
    reliability: ReliabilityConfig = field(default_factory=ReliabilityConfig)
    usage: UsageConfig = field(default_factory=UsageConfig)
    issuance: IssuanceConfig = field(default_factory=IssuanceConfig)
    annual: AnnualConfig = field(default_factory=AnnualConfig)
    correction: CorrectionConfig = field(default_factory=CorrectionConfig)
    rolling: RollingConfig = field(default_factory=RollingConfig)
    disaggregation: DisaggregationConfig = field(default_factory=DisaggregationConfig)
    evaluation: WeeklyEvaluationConfig = field(default_factory=WeeklyEvaluationConfig)


@dataclass(frozen=True)
class Settings:
    project: ProjectConfig
    paths: PathsConfig
    time: TimeConfig
    periods: PeriodsConfig
    perimeter: PerimeterConfig
    quality: QualityConfig
    topology: TopologyConfig
    selection: SelectionConfig
    gaps: GapsConfig
    reconstruction: ReconstructionConfig
    spatial: SpatialConfig
    temporal: TemporalConfig
    calendar: CalendarConfig
    scenarios: list[ScenarioConfig]
    splits: SplitsConfig
    dataset: DatasetConfig
    models: list[ModelSpec]
    evaluation: EvaluationConfig
    training: TrainingConfig = field(default_factory=TrainingConfig)
    weekly_forecast: WeeklyForecastConfig = field(default_factory=WeeklyForecastConfig)

    def scenario(self, name: str) -> ScenarioConfig:
        """Scénario de prévision par nom."""
        for s in self.scenarios:
            if s.name == name:
                return s
        raise ConfigError(f"Scénario inconnu : {name!r}")

    def to_dict(self) -> dict[str, Any]:
        """Représentation sérialisable (chemins et dates en texte)."""
        return _to_plain(self)

    def section_fingerprint(self, *sections: str) -> str:
        """Empreinte stable d'un sous-ensemble de sections (sert au cache des étapes).

        Une section peut désigner une sous-section (« weekly_forecast.adaptive_coverage ») : une étape ne
        dépend alors que des paramètres qu'elle utilise réellement.
        """
        payload = {s: _to_plain(self.section(s)) for s in sections}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def section(self, dotted: str) -> Any:
        """Valeur d'une section ou sous-section désignée par un chemin pointé."""
        obj: Any = self
        for part in dotted.split("."):
            obj = getattr(obj, part)
        return obj


# --------------------------------------------------------------------------- chargement
def load_settings(path: Path | str | None = None, overrides: list[str] | None = None,
                  root: Path | None = None) -> Settings:
    """Charge, surcharge (`section.cle=valeur`), convertit et valide la configuration."""
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not path.is_file():
        raise ConfigError(f"Fichier de configuration introuvable : {path}")
    raw = _read_with_inheritance(path)
    for item in overrides or []:
        _apply_override(raw, item)
    settings = _build(Settings, raw, "config")
    settings = _resolve_paths(settings, root or PROJECT_ROOT)
    validate_settings(settings)
    return settings


def _read_with_inheritance(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    """Lit un YAML ; la clé `extends` (chemin relatif au fichier) désigne une configuration de base,
    fusionnée récursivement (les dictionnaires sont fusionnés, les autres valeurs remplacées)."""
    path = path.resolve()
    if path in seen:
        raise ConfigError(f"Héritage circulaire de configuration : {path}")
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    base_name = raw.pop("extends", None)
    if base_name is None:
        return raw
    return _deep_merge(_read_with_inheritance(path.parent / base_name, seen + (path,)), raw)


def _deep_merge(base: dict, update: dict) -> dict:
    out = dict(base)
    for k, v in update.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _apply_override(raw: dict, item: str) -> None:
    if "=" not in item:
        raise ConfigError(f"Surcharge invalide (attendu section.cle=valeur) : {item!r}")
    key, value = item.split("=", 1)
    parts = key.strip().split(".")
    node = raw
    for p in parts[:-1]:
        if not isinstance(node.get(p), dict):
            raise ConfigError(f"Surcharge {item!r} : section {p!r} absente ou non modifiable")
        node = node[p]
    node[parts[-1]] = yaml.safe_load(value)


def _build(cls: type, data: Any, where: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{where} : un dictionnaire est attendu pour {cls.__name__}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ConfigError(f"{where} : clés inconnues {sorted(unknown)}")
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name in data:
            kwargs[f.name] = _coerce(hints[f.name], data[f.name], f"{where}.{f.name}")
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise ConfigError(f"{where} : clé obligatoire manquante {f.name!r}")
    return cls(**kwargs)


def _coerce(hint: Any, value: Any, where: str) -> Any:
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin in (typing.Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        non_null = [a for a in args if a is not type(None)]
        return _coerce(non_null[0], value, where)
    if dataclasses.is_dataclass(hint):
        return _build(hint, value, where)
    if origin is list:
        if not isinstance(value, list):
            raise ConfigError(f"{where} : liste attendue")
        return [_coerce(args[0], v, f"{where}[{i}]") for i, v in enumerate(value)]
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{where} : dictionnaire attendu")
        return dict(value)
    if hint is Any:
        return value
    if hint is Path:
        return Path(value)
    if hint is dt.date:
        if isinstance(value, dt.datetime):
            return value.date()
        if isinstance(value, dt.date):
            return value
        try:
            return dt.date.fromisoformat(str(value))
        except ValueError as e:
            raise ConfigError(f"{where} : date ISO attendue, reçu {value!r}") from e
    if hint is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{where} : booléen attendu, reçu {value!r}")
        return value
    if hint in (int, float, str):
        try:
            return hint(value)
        except (TypeError, ValueError) as e:
            raise ConfigError(f"{where} : {hint.__name__} attendu, reçu {value!r}") from e
    return value


def _resolve_paths(settings: Settings, root: Path) -> Settings:
    def res(p: Path | None) -> Path | None:
        return None if p is None else (p if p.is_absolute() else (root / p).resolve())

    paths = dataclasses.replace(settings.paths, **{f.name: res(getattr(settings.paths, f.name))
                                                   for f in dataclasses.fields(settings.paths)})
    selection = dataclasses.replace(settings.selection, segments_file=res(settings.selection.segments_file))
    return dataclasses.replace(settings, paths=paths, selection=selection)


def validate_settings(s: Settings) -> None:
    """Contrôles de cohérence : périodes, plis, scénarios, seuils."""
    p = s.periods
    if not p.development_start < p.development_end <= p.backtest_start < p.backtest_end:
        raise ConfigError("periods : on attend development_start < development_end <= backtest_start < backtest_end")
    if s.time.dst_ambiguous_policy not in {"drop", "assume_dst", "assume_standard"}:
        raise ConfigError(f"time.dst_ambiguous_policy invalide : {s.time.dst_ambiguous_policy}")
    if s.time.timestamp_convention not in {"interval_end", "interval_start"}:
        raise ConfigError(f"time.timestamp_convention invalide : {s.time.timestamp_convention}")
    if not s.splits.folds:
        raise ConfigError("splits.folds : au moins un pli est requis")
    for f in s.splits.folds:
        if not f.train_start < f.train_end < f.valid_end:
            raise ConfigError(f"pli {f.name} : train_start < train_end < valid_end attendu")
        if f.train_start < p.development_start or f.valid_end > p.development_end:
            raise ConfigError(f"pli {f.name} : en dehors de la période de développement "
                              f"(l'année de backtest ne peut pas servir à la validation)")
    if not 0 < s.gaps.short_max_hours <= s.gaps.medium_max_hours:
        raise ConfigError("gaps : 0 < short_max_hours <= medium_max_hours attendu")
    if s.reconstruction.max_gap_hours < 1:
        raise ConfigError("reconstruction.max_gap_hours >= 1 attendu")
    t0 = s.training.start_date
    if t0 is not None:
        if t0 < p.development_start:
            raise ConfigError("training.start_date antérieure au début de la période de développement")
        for f in s.splits.folds:
            if t0 >= f.train_end:
                raise ConfigError(f"training.start_date >= fin d'entraînement du pli {f.name} : entraînement vide")
    names = [sc.name for sc in s.scenarios]
    if len(set(names)) != len(names):
        raise ConfigError("scenarios : noms dupliqués")
    for sc in s.scenarios:
        if sc.kind == "rolling" and (sc.horizon_hours is None or sc.horizon_hours < 1):
            raise ConfigError(f"scénario {sc.name} : horizon_hours >= 1 requis")
        if sc.kind == "daily" and not 0 <= sc.issue_hour_local <= 23:
            raise ConfigError(f"scénario {sc.name} : issue_hour_local dans [0, 23] requis")
        if sc.kind not in {"rolling", "daily"}:
            raise ConfigError(f"scénario {sc.name} : kind doit valoir rolling ou daily")
    unknown = set(s.dataset.scenarios) - set(names)
    if unknown:
        raise ConfigError(f"dataset.scenarios : scénarios inconnus {sorted(unknown)}")
    if s.dataset.input_series not in {"observed", "causal"}:
        raise ConfigError("dataset.input_series doit valoir observed ou causal")
    if len(s.evaluation.congestion_labels) != len(s.evaluation.congestion_bins) - 1:
        raise ConfigError("evaluation : autant de libellés que d'intervalles de congestion attendus")
    model_names = [m.name for m in s.models]
    if len(set(model_names)) != len(model_names):
        raise ConfigError("models : noms dupliqués")
    validate_weekly(s)


WEEKLY_METHOD_KINDS = {"historical_mean", "same_week", "weekly_regression"}
CORRECTION_KEYS = {"method", "window_weeks", "weighting", "recency_half_life_weeks", "horizon_decay",
                   "decay_half_life_weeks"}


def validate_weekly(s: Settings) -> None:
    """Contrôles de la prévision hebdomadaire (années simulées dans le développement, méthodes cohérentes)."""
    w = s.weekly_forecast
    if not w.enabled:
        return
    p = s.periods
    start = w.history_start or p.development_start
    if start < p.development_start:
        raise ConfigError("weekly_forecast.history_start antérieure au début du développement")
    for y in w.validation_years:
        first_monday = dt.date.fromisocalendar(y, 1, 1)
        last_sunday = dt.date.fromisocalendar(y, dt.date(y, 12, 28).isocalendar().week, 7)
        if last_sunday >= p.development_end:
            raise ConfigError(f"weekly_forecast.validation_years : l'année ISO {y} déborde de la période de "
                              f"développement (l'année de backtest ne sert jamais à la validation)")
        if first_monday + dt.timedelta(days=w.issuance.annual_issue_offset_days) <= start + dt.timedelta(days=7 * w.min_history_weeks):
            raise ConfigError(f"weekly_forecast : historique insuffisant avant l'année {y}")
    bad = set(w.spatial_approaches) - {"ring", "segment"}
    if bad or not w.spatial_approaches:
        raise ConfigError(f"weekly_forecast.spatial_approaches : valeurs ring | segment attendues ({sorted(bad)})")
    validate_adaptive(s)
    i = w.issuance
    if not (0 <= i.weekday <= 6 and 0 <= i.hour_local <= 23 and 0 <= i.publication_hour_local <= 23):
        raise ConfigError("weekly_forecast.issuance : weekday dans [0, 6] et heures dans [0, 23] attendus")
    if i.data_latency_days < 0 or i.annual_issue_offset_days > 0:
        raise ConfigError("weekly_forecast.issuance : data_latency_days >= 0 et annual_issue_offset_days <= 0 "
                          "(la prévision initiale précède l'année cible)")
    names = [m.name for m in w.annual.methods]
    if not names or len(set(names)) != len(names):
        raise ConfigError("weekly_forecast.annual.methods : au moins une méthode, noms uniques")
    for m in w.annual.methods:
        if m.kind not in WEEKLY_METHOD_KINDS:
            raise ConfigError(f"weekly_forecast : type de méthode inconnu {m.kind!r}")
    for ref in (w.annual.reference_method, w.correction.base_method):
        if ref not in names:
            raise ConfigError(f"weekly_forecast : méthode A inconnue {ref!r}")
    for v in w.correction.variants:
        unknown = set(v) - CORRECTION_KEYS
        if unknown or "method" not in v or "window_weeks" not in v:
            raise ConfigError(f"weekly_forecast.correction.variants : clés inconnues {sorted(unknown)} "
                              f"ou method / window_weeks absents")
    regression = {m.name for m in w.annual.methods if m.kind == "weekly_regression"}
    for m in w.rolling.methods:
        if m.base_method not in regression:
            raise ConfigError(f"weekly_forecast.rolling : {m.name} doit reposer sur une méthode weekly_regression")
    if w.rolling.retrain_every_weeks < 1:
        raise ConfigError("weekly_forecast.rolling.retrain_every_weeks >= 1 attendu")
    for name in ("daily", "hourly", "spatial"):
        h = getattr(w.disaggregation, name)
        if not h.levels or h.min_count < 1 or h.aggregate not in {"mean", "median"}:
            raise ConfigError(f"weekly_forecast.disaggregation.{name} : niveaux, min_count >= 1, mean | median")


TARGET_SERIES = {"observed", "with_reconstructed", "adaptive", "adaptive_weekly_direct"}
ADAPTIVE_HOURLY_METHODS = ("interpolation", "spatial", "calendar_profile")
ADAPTIVE_DAILY_METHODS = ("knn", "calendar_coefficient")
SPATIAL_WEIGHTINGS = ("uniform", "invdist", "rawcorr", "residcorr")
KNN_DISTANCES = ("euclid", "mae", "norm", "combo")
CALENDAR_PROFILE_FEATURES = ("day_type", "vacation", "season")


def first_annual_cutoff(s: Settings) -> dt.date:
    """Date limite des données de la première prévision initiale simulée (fin d'ajustement par défaut)."""
    w = s.weekly_forecast
    if not w.validation_years:
        return s.periods.development_end
    i = w.issuance
    cutoffs = []
    for y in w.validation_years:
        monday = dt.date.fromisocalendar(y, 1, 1)
        day = monday + dt.timedelta(days=i.annual_issue_offset_days - (i.data_latency_days - 1))
        if i.hour_local < i.publication_hour_local:
            day -= dt.timedelta(days=1)
        cutoffs.append(day)
    return min(cutoffs)


def adaptive_fit_end(s: Settings) -> dt.date:
    """Fin (exclue) de la période d'ajustement de la reconstruction adaptative."""
    return s.weekly_forecast.adaptive_reconstruction.fit_end or first_annual_cutoff(s)


def validate_adaptive(s: Settings) -> None:
    """Paramètres de couverture, reconstruction, fiabilité et usage (D23-D26) et leurs interactions."""
    w = s.weekly_forecast
    if w.coverage_policy not in {"legacy", "adaptive"}:
        raise ConfigError("weekly_forecast.coverage_policy doit valoir legacy ou adaptive")
    if w.target_series not in TARGET_SERIES:
        raise ConfigError(f"weekly_forecast.target_series : valeurs admises {sorted(TARGET_SERIES)}")
    adaptive_target = w.target_series.startswith("adaptive")
    if adaptive_target != (w.coverage_policy == "adaptive"):
        raise ConfigError("weekly_forecast : target_series adaptive* exige coverage_policy adaptive, et "
                          "réciproquement (legacy : observed | with_reconstructed)")
    c = w.adaptive_coverage
    if not 0 < c.min_observed_hours_per_day <= 24:
        raise ConfigError("adaptive_coverage.min_observed_hours_per_day dans ]0, 24] attendu")
    if not 1 <= c.min_sufficient_days_per_week <= 7:
        raise ConfigError("adaptive_coverage.min_sufficient_days_per_week dans [1, 7] attendu")
    if c.dst_day_threshold not in {"proportional", "absolute"} or c.ring_hours not in {"equivalent", "binary"}:
        raise ConfigError("adaptive_coverage : dst_day_threshold proportional | absolute, ring_hours equivalent | binary")
    if c.spatial_filter_min_share is not None and not 0 < c.spatial_filter_min_share <= 1:
        raise ConfigError("adaptive_coverage.spatial_filter_min_share : null ou dans ]0, 1]")
    r = w.adaptive_reconstruction
    if w.coverage_policy == "adaptive" and not r.enabled:
        raise ConfigError("coverage_policy adaptive exige adaptive_reconstruction.enabled: true")
    if r.allow_full_week_reconstruction:
        raise ConfigError("adaptive_reconstruction.allow_full_week_reconstruction : la reconstruction de semaines "
                          "entières est interdite (D24)")
    if not r.hourly_methods or len(set(r.hourly_methods)) != len(r.hourly_methods) \
            or set(r.hourly_methods) - set(ADAPTIVE_HOURLY_METHODS):
        raise ConfigError(f"adaptive_reconstruction.hourly_methods : liste non vide, sans doublon, parmi "
                          f"{ADAPTIVE_HOURLY_METHODS}")
    for m, v in r.max_gap_hours.items():
        if m not in ADAPTIVE_HOURLY_METHODS or (v is not None and (not isinstance(v, int) or v < 1)):
            raise ConfigError(f"adaptive_reconstruction.max_gap_hours.{m} : méthode connue et entier >= 1 ou null")
    sp = r.spatial
    if sp.depth < 1 or sp.weighting not in SPATIAL_WEIGHTINGS or sp.min_available_neighbours < 1 \
            or sp.min_available_neighbours > 2 * sp.depth or sp.min_fit_points < 1:
        raise ConfigError("adaptive_reconstruction.spatial : depth >= 1, weighting connue, "
                          "1 <= min_available_neighbours <= 2 x depth, min_fit_points >= 1")
    cp = r.calendar_profile
    if not cp.features or cp.features[0] != "day_type" or set(cp.features) - set(CALENDAR_PROFILE_FEATURES) \
            or len(set(cp.features)) != len(cp.features):
        raise ConfigError(f"adaptive_reconstruction.calendar_profile.features : commence par day_type, parmi "
                          f"{CALENDAR_PROFILE_FEATURES}")
    if cp.level_adjustment not in {"week", "day", "none"} or cp.min_count < 1 or len(cp.ratio_bounds) != 2 \
            or not 0 < cp.ratio_bounds[0] < 1 < cp.ratio_bounds[1]:
        raise ConfigError("adaptive_reconstruction.calendar_profile : level_adjustment week | day | none, "
                          "min_count >= 1, ratio_bounds [a < 1 < b]")
    dd = r.daily_direct
    if not dd.methods or set(dd.methods) - set(ADAPTIVE_DAILY_METHODS) or not 0 < dd.max_observed_share <= 1 \
            or not 0 < dd.day_available_min_coverage <= 1:
        raise ConfigError(f"adaptive_reconstruction.daily_direct : méthodes parmi {ADAPTIVE_DAILY_METHODS}, "
                          f"parts dans ]0, 1]")
    k = r.knn
    if k.k < 1 or (k.window_weeks is not None and k.window_weeks < 1) or k.distance not in KNN_DISTANCES \
            or k.weighting not in {"simple", "weighted"} or not 1 <= k.min_common_days <= 6 \
            or not 0 <= k.spatial_blend_weight <= 1:
        raise ConfigError("adaptive_reconstruction.knn : k >= 1, window_weeks >= 1 ou null, distance connue, "
                          "weighting simple | weighted, 1 <= min_common_days <= 6, spatial_blend_weight dans [0, 1]")
    if r.fit_end is not None and r.fit_end > first_annual_cutoff(s):
        raise ConfigError(f"adaptive_reconstruction.fit_end postérieure à la date limite de la première prévision "
                          f"initiale ({first_annual_cutoff(s)}) : fuite d'information")
    if w.target_series == "adaptive_weekly_direct" and not r.weekly_direct:
        raise ConfigError("target_series adaptive_weekly_direct exige adaptive_reconstruction.weekly_direct: true")
    rel = w.reliability
    if not 0 < rel.quantile < 1:
        raise ConfigError("reliability.quantile dans ]0, 1[ attendu")
    for name, table, keys in (("cell_rmse", rel.cell_rmse, ADAPTIVE_HOURLY_METHODS),
                              ("day_rmse", rel.day_rmse, ADAPTIVE_DAILY_METHODS)):
        if set(keys) - set(table) or any(not isinstance(v, (int, float)) or v < 0 for v in table.values()):
            raise ConfigError(f"reliability.{name} : une valeur >= 0 par méthode {keys}")
    if rel.error_filter.tolerance <= 0:
        raise ConfigError("reliability.error_filter.tolerance > 0 attendu")
    wt = rel.weighting
    if wt.function != "inverse_ratio" or wt.reference_tolerance <= 0 or not 0 < wt.min_weight <= 1:
        raise ConfigError("reliability.weighting : function inverse_ratio, reference_tolerance > 0, min_weight dans ]0, 1]")
    g = rel.guards
    if (g.max_full_missing_days is not None and g.max_full_missing_days < 0) or not 0 <= g.min_raw_coverage <= 1 \
            or not 0 <= g.min_residual_coverage <= 1:
        raise ConfigError("reliability.guards : max_full_missing_days >= 0 ou null, couvertures dans [0, 1]")
    u = w.usage
    if u.corrections not in {"observed_matched", "adaptive"} or u.disaggregation != "observed" \
            or u.evaluation != "observed":
        raise ConfigError("usage : corrections observed_matched | adaptive ; disaggregation et evaluation : observed "
                          "(seules valeurs implémentées ; la vérité terrain n'est jamais reconstruite)")
    if u.corrections == "adaptive" and w.coverage_policy != "adaptive":
        raise ConfigError("usage.corrections adaptive exige coverage_policy adaptive")


def _to_plain(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, (Path, dt.date)):
        return str(obj)
    return obj


# =========================================================================== analyses historiques
# Constantes utilisées par analyse_statistique.py et analyse_correlations_spatiales.py (D7, D9, D10).
# Conservées à l'identique ; le pipeline de prévision ne les utilise pas.

# Périmètre temporel (D7)
YEARS_HISTORY = (2020, 2021, 2022, 2023, 2024, 2025)
YEARS_ANALYSIS_DEFAULT = (2022, 2023, 2024, 2025)
YEARS_BACKTEST_RESERVED = (2026,)

# Couverture (D9) — valeurs provisoires
MIN_COVERAGE_SPATIAL = 0.80   # tronçons valides / dénominateur spatial, par heure
MIN_COVERAGE_DAY = 0.90       # heures réseau valides / heures attendues, par jour
MIN_COVERAGE_WEEK = 0.90      # idem, par semaine ISO
MIN_COVERAGE_MONTH = 0.90     # idem, par mois civil
MIN_COVERAGE_YEAR = 0.90      # idem, par année (ISO ou civile selon la maille)

# Dénominateur spatial : None = théorique (tous les tronçons du périmètre).
# Le panel fixe sera déterminé sur les seules données d'entraînement et fourni explicitement (fichier d'iu_ac).
SPATIAL_PANEL_FILE: str | None = None

ENABLE_IMPUTATION = False

# Corrélations spatiales (D10) — valeur provisoire
MIN_COMMON_HOURS = 500
