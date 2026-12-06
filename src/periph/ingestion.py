"""Chargement des observations sources et typage (lecture seule des données brutes).

Responsabilités : lire le Parquet d'extraction, contrôler son schéma, restreindre au périmètre PI/PE,
convertir identifiants, mesures et horodatages, et appliquer les bornes de période. Les lignes retirées
sont tracées avec leur motif. Aucune règle de qualité (doublons, états) n'est appliquée ici : voir
`periph.quality.cleaning`.

Horodatage (D16, validé) : `t_1h` est la fin de l'heure mesurée, en heure légale de Paris. Une valeur
naïve est interprétée dans `time.source_timezone` en localisant le début d'intervalle (t_1h − 1 h) ; une
valeur avec décalage horaire est convertie directement. Les heures locales inexistantes (passage à l'heure
d'été) et ambiguës (passage à l'heure d'hiver) sont signalées et traitées selon `time.dst_ambiguous_policy`.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from periph.config import Settings
from periph.grid import HOUR, local_date_to_utc
from periph.quality.states import ExclusionReason
from periph.validation import DataValidationError

log = logging.getLogger(__name__)

RAW_COLUMNS = ("iu_ac", "libelle", "t_1h", "q", "k", "etat_barre")
_OFFSET_PATTERN = r"(?:[+-]\d{2}:?\d{2}|Z)$"


@dataclass
class LoadResult:
    """Observations typées, lignes exclues (détail) et effectifs de chargement."""

    observations: pd.DataFrame
    exclusions: pd.DataFrame
    counts: dict[str, int] = field(default_factory=dict)


# --------------------------------------------------------------------------- lecture
def read_raw_table(path: Path) -> pd.DataFrame:
    """Lit les colonnes utiles du Parquet ; les chaînes sont encodées en catégories (mémoire)."""
    if not path.is_file():
        raise FileNotFoundError(f"Fichier d'observations introuvable : {path}")
    names = pq.read_schema(path).names
    missing = [c for c in RAW_COLUMNS if c not in names]
    if missing:
        raise DataValidationError(f"{path.name} : colonnes absentes {missing}")
    table = pq.read_table(path, columns=list(RAW_COLUMNS))
    cols = []
    for name in RAW_COLUMNS:
        col = table.column(name)
        if pa.types.is_string(col.type) or pa.types.is_large_string(col.type):
            col = col.dictionary_encode()
        cols.append(col)
    return pa.table(cols, names=list(RAW_COLUMNS)).to_pandas()


def _category_values(s: pd.Series, convert) -> np.ndarray:
    """Applique `convert` (Series -> ndarray) aux seules modalités d'une catégorielle, puis redistribue.

    Le coût dépend du nombre de modalités et non du nombre de lignes. Une cellule nulle donne NaN/None.
    """
    if not isinstance(s.dtype, pd.CategoricalDtype):
        return convert(pd.Series(s.to_numpy()))
    cats = s.cat.categories
    codes = s.cat.codes.to_numpy()
    if len(cats) == 0:
        return convert(pd.Series([None] * len(s)))
    values = convert(pd.Series(cats.to_numpy()))
    out = values[np.maximum(codes, 0)]
    if out.dtype.kind == "f":
        out = np.where(codes >= 0, out, np.nan)
    else:
        out = np.where(codes >= 0, out, None)
    return out


def to_numeric(s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Valeurs numériques (float64) et masque des cellules non vides mais non convertibles."""
    if pd.api.types.is_numeric_dtype(s.dtype) and not isinstance(s.dtype, pd.CategoricalDtype):
        v = s.to_numpy(dtype="float64", na_value=np.nan)
        return v, np.zeros(len(v), dtype=bool)
    values = _category_values(s, lambda x: pd.to_numeric(x.astype("string").str.strip(), errors="coerce")
                              .to_numpy(dtype="float64", na_value=np.nan)).astype("float64")
    present = s.notna().to_numpy()
    return values, present & np.isnan(values)


def directions_from_labels(libelle: pd.Series, prefixes: dict[str, str]) -> np.ndarray:
    """Sens (clé de `prefixes`) déduit du préfixe du libellé ; None hors périmètre."""
    def convert(x: pd.Series) -> np.ndarray:
        txt = x.astype("string")
        out = np.full(len(x), None, dtype=object)
        for name, prefix in prefixes.items():
            hit = txt.str.startswith(prefix).fillna(False).to_numpy(bool)
            out[hit & (out == None)] = name  # noqa: E711 — comparaison élément par élément
        return out
    return _category_values(libelle, convert)


# --------------------------------------------------------------------------- horodatage
def _localize_flags(idx: pd.DatetimeIndex, timezone: str) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex,
                                                                    pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """Localisations (NaT si ambigu, été, hiver) et masques inexistant / ambigu d'heures locales naïves."""
    as_nat = idx.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT")
    as_dst = idx.tz_localize(timezone, ambiguous=np.ones(len(idx), bool), nonexistent="NaT")
    as_std = idx.tz_localize(timezone, ambiguous=np.zeros(len(idx), bool), nonexistent="NaT")
    nonexist = np.asarray(as_dst.isna() & ~idx.isna())
    ambig = np.asarray(as_nat.isna() & ~as_dst.isna())
    return as_nat, as_dst, as_std, nonexist, ambig


def parse_interval_start(t_raw: pd.Series, timezone: str, convention: str,
                         dst_policy: str) -> tuple[pd.Series, dict[ExclusionReason, np.ndarray]]:
    """Début d'intervalle en UTC (tz-aware) et masques des horodates rejetées par motif.

    D16 : avec `interval_end`, c'est le DÉBUT de l'intervalle (t_1h − 1 h, en heure locale naïve) qui est
    localisé : il désigne l'heure réellement mesurée. L'ambiguïté (heure répétée d'automne) est testée sur ce
    début ; la fin t_1h = 02:00 d'automne n'est donc plus rejetée (heure réelle [01:00, 02:00) non ambiguë).
    Un créneau impossible n'est jamais converti en observation : la ligne est rejetée comme inexistante si
    son début OU sa fin tombe dans l'heure sautée du printemps (t_1h = 02:00 et 03:00, toujours vides).
    """
    shift = HOUR if convention == "interval_end" else pd.Timedelta(0)

    def parse(values: pd.Series) -> pd.DataFrame:
        txt = values.astype("string").str.strip()
        has_offset = txt.str.contains(_OFFSET_PATTERN, regex=True).fillna(False).to_numpy(bool)
        out = pd.DataFrame({"ts": pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]"),
                            "unparseable": False, "nonexistent": False, "ambiguous": False})
        if has_offset.any():
            aware = pd.to_datetime(txt[has_offset], utc=True, format="ISO8601", errors="coerce")
            out.loc[has_offset, "ts"] = aware - shift
        naive_mask = ~has_offset
        if naive_mask.any():
            naive = pd.DatetimeIndex(pd.to_datetime(txt[naive_mask], format="ISO8601", errors="coerce"))
            start = naive - shift
            as_nat, as_dst, as_std, nonexist, ambig = _localize_flags(start, timezone)
            if convention == "interval_end":   # fin d'intervalle inexistante : créneau impossible
                nonexist = nonexist | _localize_flags(naive, timezone)[3]
            unparse = np.asarray(naive.isna())
            chosen = {"drop": as_nat, "assume_dst": as_dst, "assume_standard": as_std}[dst_policy]
            ts = pd.Series(chosen.tz_convert("UTC"), index=txt.index[naive_mask])
            ts[nonexist] = pd.NaT
            out.loc[naive_mask, "ts"] = ts
            out.loc[naive_mask, "nonexistent"] = nonexist
            out.loc[naive_mask, "ambiguous"] = (ambig & ~nonexist) if dst_policy == "drop" else False
            out.loc[naive_mask, "unparseable"] = unparse
        out.loc[has_offset, "unparseable"] = out.loc[has_offset, "ts"].isna()
        return out

    if pd.api.types.is_datetime64_any_dtype(t_raw.dtype):
        t_raw = t_raw.dt.strftime("%Y-%m-%dT%H:%M:%S%z") if getattr(t_raw.dt, "tz", None) else \
            t_raw.dt.strftime("%Y-%m-%dT%H:%M:%S")
    if isinstance(t_raw.dtype, pd.CategoricalDtype):
        parsed = parse(pd.Series(t_raw.cat.categories.to_numpy()))
        codes = t_raw.cat.codes.to_numpy()
        safe = np.where(codes < 0, 0, codes)
        ts = pd.Series(pd.DatetimeIndex(parsed["ts"]).take(safe), index=t_raw.index)
        masks = {k: parsed[c].to_numpy(bool)[safe] for k, c in
                 ((ExclusionReason.UNPARSEABLE_TIMESTAMP, "unparseable"),
                  (ExclusionReason.DST_NONEXISTENT, "nonexistent"),
                  (ExclusionReason.DST_AMBIGUOUS, "ambiguous"))}
        null = codes < 0
        masks[ExclusionReason.UNPARSEABLE_TIMESTAMP] |= null
        ts[null] = pd.NaT
    else:
        parsed = parse(t_raw.reset_index(drop=True))
        ts = pd.Series(parsed["ts"].to_numpy(), index=t_raw.index)
        masks = {ExclusionReason.UNPARSEABLE_TIMESTAMP: parsed["unparseable"].to_numpy(bool),
                 ExclusionReason.DST_NONEXISTENT: parsed["nonexistent"].to_numpy(bool),
                 ExclusionReason.DST_AMBIGUOUS: parsed["ambiguous"].to_numpy(bool)}
    return ts, masks


# --------------------------------------------------------------------------- assemblage
def load_observations(settings: Settings, path: Path | None = None,
                      include_backtest: bool = False) -> LoadResult:
    """Observations typées du périmètre et de la période autorisée, avec traçabilité des retraits.

    `include_backtest=False` (défaut) : les lignes de la période de backtest sont retirées dès la lecture
    et seul leur nombre est conservé ; aucune de leurs valeurs n'atteint les étapes suivantes.
    """
    path = path or settings.paths.raw_observations
    raw = read_raw_table(path)
    counts: dict[str, int] = {"rows_read": len(raw)}
    log.info("Lecture de %s : %s lignes", path.name, f"{len(raw):,}")

    direction = directions_from_labels(raw["libelle"], settings.perimeter.direction_prefixes)
    in_perimeter = direction != None  # noqa: E711
    counts["rows_outside_perimeter"] = int((~in_perimeter).sum())
    raw = raw.loc[in_perimeter].reset_index(drop=True)
    direction = direction[in_perimeter]

    iu_ac, bad_id = to_numeric(raw["iu_ac"])
    bad_id = bad_id | np.isnan(iu_ac) | (np.nan_to_num(iu_ac) != np.floor(np.nan_to_num(iu_ac)))
    ts, ts_masks = parse_interval_start(raw["t_1h"], settings.time.source_timezone,
                                        settings.time.timestamp_convention, settings.time.dst_ambiguous_policy)

    p = settings.periods
    tz = settings.time.source_timezone
    dev_lo, dev_hi = local_date_to_utc(p.development_start, tz), local_date_to_utc(p.development_end, tz)
    bt_lo, bt_hi = local_date_to_utc(p.backtest_start, tz), local_date_to_utc(p.backtest_end, tz)
    valid_ts = ts.notna().to_numpy()
    in_dev = ((ts >= dev_lo) & (ts < dev_hi)).to_numpy()
    in_bt = ((ts >= bt_lo) & (ts < bt_hi)).to_numpy()

    reason = np.full(len(raw), None, dtype=object)
    ordered: list[tuple[ExclusionReason, np.ndarray]] = [
        (ExclusionReason.INVALID_SEGMENT_ID, bad_id),
        (ExclusionReason.UNPARSEABLE_TIMESTAMP, ts_masks[ExclusionReason.UNPARSEABLE_TIMESTAMP]),
        (ExclusionReason.DST_NONEXISTENT, ts_masks[ExclusionReason.DST_NONEXISTENT]),
        (ExclusionReason.DST_AMBIGUOUS, ts_masks[ExclusionReason.DST_AMBIGUOUS]),
        (ExclusionReason.RESERVED_BACKTEST, in_bt & (not include_backtest)),
        (ExclusionReason.OUTSIDE_STUDY_PERIOD, valid_ts & ~in_dev & ~in_bt),
    ]
    for r, mask in ordered:  # premier motif rencontré = motif retenu
        hit = mask & (reason == None)  # noqa: E711
        reason[hit] = str(r)
        counts[f"excluded_{r}"] = int(hit.sum())
    excluded = reason != None  # noqa: E711

    # Détail des exclusions, sauf la période réservée dont seul l'effectif est conservé.
    detail = np.flatnonzero(excluded & (reason != str(ExclusionReason.RESERVED_BACKTEST)))
    exclusions = pd.DataFrame({
        "iu_ac": pd.array(np.where(bad_id, np.nan, iu_ac)[detail], dtype="Float64").astype("Int64"),
        "t_1h_raw": raw["t_1h"].iloc[detail].astype("string").to_numpy(),
        "ts_utc": ts.iloc[detail].reset_index(drop=True),
        "reason": reason[detail].astype(str),
    })

    keep = np.flatnonzero(~excluded)
    k, k_bad = to_numeric(raw["k"])
    q, q_bad = to_numeric(raw["q"])
    eb, eb_bad = to_numeric(raw["etat_barre"])
    labels = pd.DataFrame({"iu_ac": iu_ac[keep], "libelle": raw["libelle"].iloc[keep].to_numpy()})
    n_labels = labels.groupby("iu_ac", observed=True)["libelle"].nunique()
    obs = pd.DataFrame({
        "iu_ac": iu_ac[keep].astype(np.int32),
        "direction": pd.Categorical(direction[keep], categories=list(settings.perimeter.direction_prefixes)),
        "ts_utc": ts.iloc[keep].reset_index(drop=True),
        "k": k[keep],
        "q": q[keep],
        "etat_barre": eb[keep],
        "k_non_numeric": k_bad[keep],
        "q_non_numeric": q_bad[keep],
        "etat_barre_non_numeric": eb_bad[keep],
    })
    counts["rows_kept"] = len(obs)
    counts["segments"] = int(n_labels.size)
    counts["segments_with_several_labels"] = int((n_labels > 1).sum())
    for name in settings.perimeter.direction_prefixes:
        counts[f"segments_{name}"] = int(obs.loc[obs["direction"] == name, "iu_ac"].nunique())
    log.info("Observations conservées : %s | exclues : %s", f"{len(obs):,}", f"{int(excluded.sum()):,}")
    obs = obs.sort_values(["iu_ac", "ts_utc"], kind="stable").reset_index(drop=True)
    return LoadResult(obs, exclusions, counts)
