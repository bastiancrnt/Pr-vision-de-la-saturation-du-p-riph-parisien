"""Estimation de coefficients conditionnels avec repli hiérarchique.

Un niveau est une liste de clés (colonnes) ; les niveaux vont du plus spécifique au plus général. Pour une
requête, le premier niveau dont la cellule est suffisamment renseignée (`min_count` observations) est
retenu. Avec des clés supplémentaires (`extra`, ex. l'heure), un niveau n'est retenu que si TOUTES les
valeurs de `extra` sont renseignées : un profil horaire n'est jamais assemblé à partir de niveaux différents.
Un niveau dont une clé est absente des données (ex. `iu_ac` pour un cercle) est ignoré.
Si aucun niveau n'est suffisamment renseigné, le plus général disponible est utilisé quel que soit son
effectif (`level = nombre de niveaux`) ; `level = -1` signale l'absence totale d'estimation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

ALL_KEY = "_all"


@dataclass
class HierarchicalTable:
    """Coefficients estimés à chaque niveau (valeur agrégée, écart-type, effectif)."""

    levels: list[list[str]]
    tables: list[pd.DataFrame]          # par niveau : clés + extra + value, std, n
    extra: list[str]
    extra_values: list = field(default_factory=list)
    min_count: int = 1

    def stats(self) -> pd.DataFrame:
        """Toutes les cellules de tous les niveaux (diagnostic : effectifs, dispersion)."""
        frames = []
        for i, (keys, t) in enumerate(zip(self.levels, self.tables)):
            f = t.copy()
            f.insert(0, "level", i)
            f.insert(1, "level_keys", "+".join(keys) or "(global)")
            frames.append(f.drop(columns=[ALL_KEY], errors="ignore"))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _with_all(frame: pd.DataFrame) -> pd.DataFrame:
    return frame if ALL_KEY in frame else frame.assign(**{ALL_KEY: 0})


def fit_hierarchy(frame: pd.DataFrame, value: str, levels: list[list[str]], extra: list[str] | None = None,
                  aggregate: str = "mean", min_count: int = 1) -> HierarchicalTable:
    """Ajuste les coefficients de chaque niveau sur `frame` (une ligne par observation de `value`)."""
    extra = list(extra or [])
    frame = _with_all(frame)
    kept_levels, tables = [], []
    for keys in levels:
        if not set(keys) <= set(frame.columns):
            continue
        by = (list(keys) or [ALL_KEY]) + extra
        g = frame.groupby(by, observed=True)[value]
        t = g.agg(value=aggregate, std="std", n="size").reset_index()
        kept_levels.append(list(keys))
        tables.append(t)
    if not kept_levels:
        raise ValueError(f"Aucun niveau utilisable parmi {levels} (colonnes : {list(frame.columns)})")
    values = sorted(frame[extra[0]].unique().tolist()) if extra else []
    return HierarchicalTable(kept_levels, tables, extra, values, min_count)


def lookup(table: HierarchicalTable, query: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Valeurs pour chaque ligne de `query` (clés seulement) et niveau retenu.

    Sans `extra` : vecteur (n,). Avec un `extra` : matrice (n, len(extra_values)), colonnes dans l'ordre
    de `table.extra_values`.
    """
    query = _with_all(query.reset_index(drop=True))
    n = len(query)
    width = len(table.extra_values) if table.extra else 1
    out = np.full((n, width), np.nan)
    level_used = np.full(n, -1, dtype=np.int16)
    fallback_order = list(range(len(table.levels))) + [len(table.levels) - 1]
    for pos, i in enumerate(fallback_order):
        last_resort = pos == len(table.levels)
        todo = level_used < 0
        if not todo.any():
            break
        keys = table.levels[i] or [ALL_KEY]
        t = table.tables[i]
        if table.extra:
            wide = t.pivot_table(index=keys, columns=table.extra[0], values="value", observed=True)
            cnt = t.pivot_table(index=keys, columns=table.extra[0], values="n", observed=True)
            wide = wide.reindex(columns=table.extra_values)
            cnt = cnt.reindex(columns=table.extra_values).fillna(0)
            ok = wide.notna().all(axis=1) & ((cnt >= table.min_count).all(axis=1) | last_resort)
            wide = wide[ok]
        else:
            ok = t["value"].notna() & ((t["n"] >= table.min_count) | last_resort)
            wide = t.loc[ok].set_index(keys)[["value"]]
        if wide.empty:
            continue
        q = query.loc[todo, keys]
        idx = wide.index.get_indexer(pd.MultiIndex.from_frame(q) if len(keys) > 1 else pd.Index(q[keys[0]]))
        hit = idx >= 0
        rows = np.flatnonzero(todo)[hit]
        out[rows] = wide.to_numpy()[idx[hit]]
        level_used[rows] = -2 if last_resort else i
    level_used = np.where(level_used == -2, len(table.levels), level_used)
    return (out if table.extra else out[:, 0]), level_used


def stability_table(frame: pd.DataFrame, value: str, keys: list[str], extra: list[str] | None = None,
                    period: str = "iso_year") -> pd.DataFrame:
    """Stabilité dans le temps : moyenne par période puis dispersion entre périodes, par cellule."""
    by = [k for k in keys if k in frame.columns] + list(extra or [])
    if not by:
        by = [ALL_KEY]
        frame = _with_all(frame)
    per = frame.groupby(by + [period], observed=True)[value].mean().rename("period_mean").reset_index()
    out = per.groupby(by, observed=True)["period_mean"].agg(n_periods="size", mean_of_periods="mean",
                                                           std_between_periods="std", min="min", max="max")
    out["cv_between_periods"] = out["std_between_periods"] / out["mean_of_periods"].abs()
    return out.reset_index()
