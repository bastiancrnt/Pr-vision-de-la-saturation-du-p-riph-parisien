"""Facteurs de forme figés d'une année simulée, reconstruits à l'identique pour l'analyse (D20, D22).

La simulation n'enregistre que les niveaux hebdomadaires ; les prévisions journalières et horaires s'en
déduisent exactement par les facteurs de forme (coefficients journaliers, parts spatiales, profils horaires)
ajustés une fois par année sur les données antérieures à la prévision initiale. Ces facteurs ne sont pas
enregistrés : ils sont réajustés ici par les mêmes fonctions (`periph.weekly.simulation.fit_profiles`,
`build_shape`), avec la configuration figée de l'exécution. Aucune prévision hebdomadaire n'est recalculée.

Garde-fou : les statistiques des tables réajustées et les contrôles de cohérence sont comparés à ceux que la
simulation a enregistrés (`weekly/<année>/<approche>/*.csv`) ; tout écart est signalé.
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pandas as pd

from periph.run_analysis.context import RunArtifacts

log = logging.getLogger(__name__)
STAT_TABLES = ("daily_coefficient_stats", "hourly_profile_stats", "spatial_share_stats", "levels_used")


@dataclass
class YearShape:
    year: int
    approach: str
    shape: object                      # periph.disaggregation.chain.ShapeModel
    weeks: pd.DataFrame                # semaines ISO de l'année (ordre des colonnes des niveaux)
    diag: dict = field(default_factory=dict)

    @property
    def unit_ids(self) -> list[str]:
        return [u for u, _ in self.shape.units]


class ShapeStore:
    """Cellules observées, index temporel et facteurs de forme par (année, approche), calculés à la demande."""

    def __init__(self, art: RunArtifacts) -> None:
        from periph.pipeline.steps import WEEKLY_TABLES, weekly_cells
        from periph.weekly.simulation import WeeklyInputs
        s = art.settings
        self.art = art
        self.w = s.weekly_forecast
        ctx = SimpleNamespace(settings=s, processed=art.processed)
        self.cells, self.tindex, self.weeks = weekly_cells(ctx)
        weekly = art.processed.read_parquet(WEEKLY_TABLES["weekly"])
        daily = art.processed.read_parquet(WEEKLY_TABLES["daily"])
        self.inputs = WeeklyInputs(self.cells, self.tindex, {a: g for a, g in weekly.groupby("approach")},
                                   {a: g for a, g in daily.groupby("approach")}, self.weeks, s.time.source_timezone,
                                   s.periods.development_start)
        self._cache: dict[tuple[int, str], YearShape] = {}
        lo, hi = s.quality.k_min, s.quality.k_max
        self.bounds = (lo, hi) if self.w.disaggregation.clip_to_bounds else None

    def get(self, year: int, approach: str) -> YearShape:
        key = (year, approach)
        if key not in self._cache:
            from periph.disaggregation.chain import build_shape, year_rows
            from periph.weekly.calendar_weeks import weeks_of_iso_year
            from periph.weekly.issuance import annual_issue
            from periph.weekly.simulation import fit_profiles
            w = self.w
            start = pd.Timestamp(w.history_start or self.inputs.development_start)
            ai = annual_issue(year, w.issuance, self.inputs.timezone)
            tables, diag = fit_profiles(self.inputs, approach, w, start, ai.cutoff_date)
            rows = year_rows(self.tindex, year)
            shape = build_shape(approach, self.cells, self.tindex, rows, tables["daily"], tables["hourly"],
                                tables.get("spatial"))
            diag["levels_used"] = pd.concat(
                [pd.Series(v.ravel()).value_counts().rename_axis("level").reset_index(name="n").assign(table=k)
                 for k, v in shape.levels_used.items()], ignore_index=True)
            self._cache[key] = YearShape(year, approach, shape, weeks_of_iso_year(self.weeks, year), diag)
            log.info("Facteurs de forme reconstruits : %d / %s", year, approach)
        return self._cache[key]

    def rows(self, year: int) -> slice:
        from periph.disaggregation.chain import year_rows
        return year_rows(self.tindex, year)

    def k_obs(self, year: int) -> np.ndarray:
        return self.cells.k_obs[self.rows(year)]

    def matched_factor(self, year: int, approach: str) -> np.ndarray:
        ys = self.get(year, approach)
        return ys.shape.matched_factor(np.isfinite(self.k_obs(year)))

    def days(self, year: int) -> pd.DataFrame:
        """Attributs des jours de l'année ISO (ordre des jours de la forme)."""
        rows = self.rows(year)
        d = self.tindex.day_of_row[rows]
        return self.tindex.days.iloc[d[0]:d[-1] + 1].reset_index(drop=True)

    def hour_of_row(self, year: int) -> np.ndarray:
        return np.asarray(self.cells.grid.hour_local)[self.rows(year)]

    # ------------------------------------------------------------------ contrôle de fidélité
    def validate(self, year: int, approach: str) -> pd.DataFrame:
        """Compare les tables réajustées à celles enregistrées par la simulation (écart maximal de `value`)."""
        ys = self.get(year, approach)
        rows = []
        for name in STAT_TABLES:
            saved = self.art.csv(f"weekly/{year}/{approach}/{name}.csv")
            mine = ys.diag.get(name)
            if saved is None or mine is None:
                if saved is not None or mine is not None:
                    rows.append({"table": name, "status": "non comparable", "n_saved": None if saved is None else len(saved),
                                 "n_rebuilt": None if mine is None else len(mine), "max_abs_diff": np.nan})
                continue
            mine = pd.read_csv(io.StringIO(mine.to_csv(index=False)))      # mêmes types que le CSV enregistré
            value = "n" if name == "levels_used" else "value"
            keys = [c for c in saved.columns if c not in ("value", "std", "n")] if value == "value" else ["level", "table"]
            a = saved.assign(**{k: saved[k].astype(str) for k in keys})
            b = mine.assign(**{k: mine[k].astype(str) for k in keys if k in mine})
            m = a.merge(b, on=keys, how="outer", suffixes=("_saved", "_rebuilt"), indicator=True)
            diff = (m[f"{value}_saved"] - m[f"{value}_rebuilt"]).abs()
            ok = (m["_merge"] == "both").all() and float(diff.max(skipna=True) if len(diff) else 0.0) < 1e-9
            rows.append({"table": name, "status": "identique" if ok else "écart", "n_saved": len(saved),
                         "n_rebuilt": len(mine), "max_abs_diff": float(diff.max(skipna=True)) if len(diff) else 0.0,
                         "rows_only_one_side": int((m["_merge"] != "both").sum())})
        return pd.DataFrame(rows).assign(year=year, approach=approach)
