"""Construction du dataset de modélisation d'un scénario (une ligne = un tronçon x une heure cible).

Colonnes, par groupe (voir `COLUMN_GROUPS`) :
- identifiants : scenario, iu_ac, direction, target_ts_utc, anchor_ts_utc, horizon_h ;
- cible : target_k (observé ; reconstruit seulement si autorisé pour l'entraînement) ;
- qualité : target_is_observed, target_source, anchor_input_source, hours_since_obs ;
- métadonnées : target_ts_local ;
- variables explicatives : catalogue renvoyé avec le dataset.

Disponibilité : les variables observées sont calculées à l'ancre a = t - h ; les retards saisonniers
utilisent t - P * ceil(h / P) <= a ; le calendrier et le profil (ajusté sur la période de préparation)
sont connus à l'avance. `validate_dataset` vérifie ces propriétés ligne par ligne.

Coût : les matrices de variables ancrées ne sont calculées que sur les lignes [min(a) - profondeur, max(a)]
du lot en cours (profondeur = max des `lookback_h` du catalogue), pas sur toute la grille à chaque lot.
Le résultat est identique (testé) ; seule la variable `hours_since_obs`, d'historique non borné, est
calculée une fois sur toute la grille et partagée entre lots et scénarios.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from periph.config import DatasetConfig, ScenarioConfig, SpatialConfig, TemporalConfig
from periph.features.catalog import Availability, FeatureSpec, check_catalog
from periph.features.spatial import spatial_feature_specs
from periph.features.temporal import anchor_feature_specs, hours_since_valid, seasonal_offset
from periph.grid import HourlyGrid
from periph.modeling.targets import anchor_indices
from periph.profiles import weekly_slots
from periph.quality.states import ValueSource
from periph.validation import (DataValidationError, require_columns, require_finite, require_no_missing,
                               require_unique)

log = logging.getLogger(__name__)

ID_COLUMNS = ["scenario", "iu_ac", "direction", "target_ts_utc", "anchor_ts_utc", "horizon_h"]
TARGET_COLUMN = "target_k"
QUALITY_COLUMNS = ["target_is_observed", "target_source", "anchor_input_source", "hours_since_obs"]
METADATA_COLUMNS = ["target_ts_local"]
CALENDAR_COLUMNS = ["hour_local", "dow_local", "is_weekend", "month", "hour_sin", "hour_cos", "dow_sin",
                    "dow_cos", "doy_sin", "doy_cos", "is_holiday", "is_bridge_day", "is_day_before_holiday",
                    "is_day_after_holiday", "is_school_bridge", "vacation_week_category", "is_vacation_day",
                    "is_back_to_school_day"]


@dataclass
class DatasetInputs:
    """Tout ce qui est nécessaire à la construction ; les matrices partagent la grille et l'ordre des colonnes."""

    grid: HourlyGrid
    segments: np.ndarray            # iu_ac par colonne
    segment_table: pd.DataFrame     # iu_ac, direction, position, selected
    neighbours: pd.DataFrame        # table des voisins (topologie)
    k_observed: np.ndarray          # (T, S) k valide observé, NaN sinon
    k_input: np.ndarray             # (T, S) série d'entrée des variables (observée ou causale)
    input_source: np.ndarray        # (T, S) ValueSource de k_input
    k_target: np.ndarray            # (T, S) cible (observée, ou hors ligne si autorisé)
    target_source: np.ndarray       # (T, S) ValueSource de k_target
    profile: np.ndarray             # (S, 168) ajusté sur la période de préparation
    calendar: pd.DataFrame          # variables calendaires par ligne de la grille (T lignes)
    _hours_since_obs: np.ndarray | None = field(default=None, repr=False)

    @property
    def hours_since_obs(self) -> np.ndarray:
        """(T, S) heures depuis la dernière observation réelle valide ; calculé une fois."""
        if self._hours_since_obs is None:
            self._hours_since_obs = hours_since_valid(np.isfinite(self.k_observed))
        return self._hours_since_obs


@dataclass
class ScenarioDataset:
    frame: pd.DataFrame
    features: list[FeatureSpec]

    @property
    def feature_names(self) -> list[str]:
        return [f.name for f in self.features]


def build_dataset(inputs: DatasetInputs, scenario: ScenarioConfig, temporal: TemporalConfig,
                  spatial: SpatialConfig, dataset_cfg: DatasetConfig,
                  row_filter: np.ndarray | None = None) -> ScenarioDataset:
    """Dataset d'un scénario ; une colonne de variable est calculée puis libérée à la fois.

    `row_filter` (booléen sur les lignes de la grille) restreint les heures CIBLES (ex. une année à la fois
    pour borner la mémoire) ; les variables utilisent toujours tout l'historique antérieur à l'ancre.
    """
    grid = inputs.grid
    seg = inputs.segment_table.set_index("iu_ac").loc[inputs.segments]
    selected_cols = np.flatnonzero(seg["selected"].to_numpy(bool))
    anchor = anchor_indices(scenario, grid)
    horizon_all = np.arange(len(grid)) - anchor

    # Lignes cibles : tronçons retenus, cible connue, ancre dans la grille, horizon >= 1.
    target_ok = np.isfinite(inputs.k_target[:, selected_cols])
    if not dataset_cfg.train_on_reconstructed_targets:
        target_ok &= inputs.target_source[:, selected_cols] == ValueSource.OBSERVED
    row_ok = (anchor >= 0) & (horizon_all >= 1)
    if row_filter is not None:
        row_ok &= row_filter
    t_idx, c_rel = np.nonzero(target_ok & row_ok[:, None])
    s_idx = selected_cols[c_rel]
    a_idx = anchor[t_idx]
    h = horizon_all[t_idx]
    log.info("Scénario %s : %s lignes cibles", scenario.name, f"{len(t_idx):,}")

    times = grid.times_utc
    cols: dict[str, np.ndarray] = {
        "scenario": pd.Categorical.from_codes(np.zeros(len(t_idx), dtype=np.int8), [scenario.name]),
        "iu_ac": inputs.segments[s_idx].astype(np.int32),
        "direction": pd.Categorical(seg["direction"].to_numpy())[s_idx],
        "target_ts_utc": times[t_idx],
        "anchor_ts_utc": times[a_idx],
        "horizon_h": h.astype(np.int16),
        "target_ts_local": grid.times_local[t_idx],
        TARGET_COLUMN: inputs.k_target[t_idx, s_idx].astype(np.float32),
        "target_source": inputs.target_source[t_idx, s_idx],
        "anchor_input_source": inputs.input_source[a_idx, s_idx],
        "hours_since_obs": inputs.hours_since_obs[a_idx, s_idx],
    }
    cols["target_is_observed"] = cols["target_source"] == ValueSource.OBSERVED

    specs: list[FeatureSpec] = []
    x = inputs.k_input
    generators = anchor_feature_specs(temporal.anchor_lags_hours, temporal.rolling_windows_hours,
                                      temporal.rolling_statistics, temporal.change_lags_hours)
    ring_of_col = pd.Categorical(seg["direction"]).codes
    generators += spatial_feature_specs(inputs.segments, inputs.neighbours, ring_of_col,
                                        spatial.max_neighbour_distance, spatial.neighbour_lags_hours,
                                        spatial.ring_aggregates, spatial.congestion_threshold)
    # Fenêtre de calcul : lignes nécessaires aux ancres du lot (résultat identique au calcul complet).
    lookback = max((spec.lookback_h for spec, _ in generators), default=0)
    lo = max(0, int(a_idx.min()) - lookback) if len(a_idx) else 0
    hi = int(a_idx.max()) + 1 if len(a_idx) else 0
    xw, aw = x[lo:hi], a_idx - lo
    for spec, fn in generators:
        cols[spec.name] = fn(xw)[aw, s_idx].astype(np.float32)
        specs.append(spec)

    for period in temporal.seasonal_periods_hours:
        src = t_idx - seasonal_offset(h, period)
        if np.any(src > a_idx):
            raise DataValidationError(f"Retard saisonnier {period} h postérieur à l'ancre")
        vals = np.full(len(t_idx), np.nan, dtype=np.float32)
        ok = src >= 0
        vals[ok] = x[src[ok], s_idx[ok]]
        name = f"k_seasonal_{period}h"
        cols[name] = vals
        specs.append(FeatureSpec(name, "temporal", Availability.OBSERVED_AT_ANCHOR,
                                 f"k à la même heure, {period} h x ceil(h / {period}) avant la cible", 0))

    slots = weekly_slots(grid)
    if temporal.include_profile:
        cols["k_profile"] = inputs.profile[s_idx, slots[t_idx]].astype(np.float32)
        cols["k_anchor_anomaly"] = (x[a_idx, s_idx] - inputs.profile[s_idx, slots[a_idx]]).astype(np.float32)
        specs += [FeatureSpec("k_profile", "profile", Availability.FITTED_ON_PREPARATION,
                              "k moyen du tronçon pour le créneau (jour, heure) de la cible"),
                  FeatureSpec("k_anchor_anomaly", "profile", Availability.OBSERVED_AT_ANCHOR,
                              "écart de k au profil à l'ancre", 0)]

    cal = inputs.calendar.iloc[t_idx].reset_index(drop=True)
    for c in CALENDAR_COLUMNS:
        cols[c] = cal[c].to_numpy() if c != "vacation_week_category" else cal[c].array
        specs.append(FeatureSpec(c, "calendar", Availability.KNOWN_IN_ADVANCE, f"calendrier de la cible : {c}"))
    cols["ring_position"] = seg["position"].to_numpy()[s_idx].astype(np.int16)
    specs.append(FeatureSpec("ring_position", "static", Availability.STATIC, "position du tronçon sur l'anneau"))

    check_catalog(specs)
    frame = pd.DataFrame(cols)
    frame["target_ts_utc"] = pd.to_datetime(frame["target_ts_utc"], utc=True)
    frame["anchor_ts_utc"] = pd.to_datetime(frame["anchor_ts_utc"], utc=True)
    frame = frame.sort_values(["target_ts_utc", "iu_ac"], kind="stable").reset_index(drop=True)
    ds = ScenarioDataset(frame, specs)
    validate_dataset(ds)
    return ds


def validate_dataset(ds: ScenarioDataset) -> None:
    """Contrats d'un dataset : clés, alignement cible/ancre, types, valeurs infinies."""
    f = ds.frame
    require_columns(f, ID_COLUMNS + [TARGET_COLUMN] + QUALITY_COLUMNS + ds.feature_names, "dataset")
    require_unique(f, ["iu_ac", "target_ts_utc"], "dataset")
    require_no_missing(f, ID_COLUMNS + [TARGET_COLUMN], "dataset")
    if not (f["anchor_ts_utc"] < f["target_ts_utc"]).all():
        raise DataValidationError("dataset : une ancre n'est pas antérieure à sa cible")
    gap_h = (f["target_ts_utc"] - f["anchor_ts_utc"]) / pd.Timedelta(hours=1)
    if not np.array_equal(gap_h.to_numpy(), f["horizon_h"].to_numpy(dtype="float64")):
        raise DataValidationError("dataset : horizon incohérent avec ancre et cible")
    numeric = [c for c in ds.feature_names if pd.api.types.is_float_dtype(f[c].dtype)]
    require_finite(f, numeric + [TARGET_COLUMN], "dataset")
    if not f["target_ts_utc"].is_monotonic_increasing:
        raise DataValidationError("dataset : lignes non triées par horodate cible")
