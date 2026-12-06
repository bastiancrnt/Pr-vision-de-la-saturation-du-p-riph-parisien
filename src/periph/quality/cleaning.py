"""Déduplication et qualification des observations (sans modification des valeurs).

- Doublon identique : plusieurs lignes (iu_ac, début d'heure) aux valeurs identiques sur
  `quality.dedup_value_columns` (NaN considéré égal à NaN) -> une seule ligne conservée.
- Doublon contradictoire : valeurs différentes -> toutes les lignes de la clé sont retirées (D10),
  car aucune n'est plus crédible qu'une autre.
- État d'une observation conservée : voir `ObsState`. Un k nul est une mesure valide, jamais un manquant.
  `q` manquant est un indicateur séparé : la cible est k (D4).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from periph.config import QualityConfig
from periph.quality.states import ExclusionReason, ObsState
from periph.validation import require_columns, require_unique

log = logging.getLogger(__name__)

KEY = ["iu_ac", "ts_utc"]


def deduplicate(obs: pd.DataFrame, value_columns: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Retire les copies identiques et les clés contradictoires ; renvoie (observations, exclusions, effectifs)."""
    require_columns(obs, KEY + value_columns, "observations")
    dup_any = obs.duplicated(KEY, keep=False).to_numpy()
    counts = {"duplicate_keys": 0, "duplicate_identical_keys": 0, "duplicate_identical_rows_removed": 0,
              "duplicate_contradictory_keys": 0, "duplicate_contradictory_rows_removed": 0}
    if not dup_any.any():
        return obs, _empty_exclusions(), counts

    sub = obs.loc[dup_any, KEY + value_columns]
    n_distinct = sub.groupby(KEY, observed=True, sort=False)[value_columns].nunique(dropna=False)
    contradictory = (n_distinct > 1).any(axis=1)
    contra_keys = n_distinct.index[contradictory.to_numpy()]
    in_contra = np.zeros(len(obs), dtype=bool)
    if len(contra_keys):
        in_contra[np.flatnonzero(dup_any)] = pd.MultiIndex.from_frame(sub[KEY]).isin(contra_keys)
    extra_copy = obs.duplicated(KEY, keep="first").to_numpy() & ~in_contra

    counts.update({
        "duplicate_keys": int(len(n_distinct)),
        "duplicate_identical_keys": int((~contradictory).sum()),
        "duplicate_identical_rows_removed": int(extra_copy.sum()),
        "duplicate_contradictory_keys": int(contradictory.sum()),
        "duplicate_contradictory_rows_removed": int(in_contra.sum()),
    })
    removed = extra_copy | in_contra
    excl = obs.loc[removed, KEY].copy()
    excl["reason"] = np.where(in_contra[removed], str(ExclusionReason.DUPLICATE_CONTRADICTORY),
                              str(ExclusionReason.DUPLICATE_IDENTICAL))
    out = obs.loc[~removed].reset_index(drop=True)
    require_unique(out, KEY, "observations dédupliquées")
    log.info("Doublons : %s clés identiques (%s lignes retirées), %s clés contradictoires (%s lignes retirées)",
             counts["duplicate_identical_keys"], counts["duplicate_identical_rows_removed"],
             counts["duplicate_contradictory_keys"], counts["duplicate_contradictory_rows_removed"])
    return out, excl.reset_index(drop=True), counts


def _empty_exclusions() -> pd.DataFrame:
    return pd.DataFrame({"iu_ac": pd.Series(dtype="int32"),
                         "ts_utc": pd.Series(dtype="datetime64[ns, UTC]"),
                         "reason": pd.Series(dtype="object")})


def classify_observations(obs: pd.DataFrame, cfg: QualityConfig) -> pd.DataFrame:
    """Ajoute `state` (ObsState) et `q_missing` ; les valeurs sources ne sont pas modifiées."""
    require_columns(obs, ["etat_barre", "k", "q"], "observations")
    eb = obs["etat_barre"].to_numpy(dtype="float64", na_value=np.nan)
    k = obs["k"].to_numpy(dtype="float64", na_value=np.nan)
    state = np.full(len(obs), ObsState.VALID, dtype=np.int8)
    is_open = eb == cfg.etat_barre_open
    is_closed = eb == cfg.etat_barre_closed
    # Ordre d'évaluation : barré, puis invalide/inconnu, puis qualité de k sur les tronçons ouverts.
    state[is_closed] = ObsState.CLOSED
    state[~is_open & ~is_closed] = ObsState.INVALID
    state[is_open & np.isnan(k)] = ObsState.K_MISSING
    out_of_range = is_open & ~np.isnan(k) & ((k < cfg.k_min) | (k > cfg.k_max))
    state[out_of_range] = ObsState.OUT_OF_RANGE
    out = obs.copy()
    out["state"] = state
    q = out["q"].to_numpy(dtype="float64", na_value=np.nan)
    out["q_missing"] = np.isnan(q)
    out["q_out_of_range"] = ~np.isnan(q) & (q < cfg.q_min)
    return out


def quality_summary(obs: pd.DataFrame, timezone: str) -> pd.DataFrame:
    """Effectifs par année locale, sens et état, avec indicateurs de q manquant."""
    year = obs["ts_utc"].dt.tz_convert(timezone).dt.year.rename("year_local")
    state = pd.Series(pd.Categorical.from_codes(obs["state"].to_numpy(),
                                                categories=[s.name.lower() for s in ObsState]), name="state")
    frame = pd.DataFrame({"year_local": year.to_numpy(), "direction": obs["direction"].to_numpy(),
                          "state": state.to_numpy(), "q_missing": obs["q_missing"].to_numpy()})
    return (frame.groupby(["year_local", "direction", "state"], observed=True)
            .agg(n_rows=("q_missing", "size"), n_q_missing=("q_missing", "sum"))
            .reset_index())
