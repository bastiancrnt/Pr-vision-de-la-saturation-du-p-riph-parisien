"""Calendrier d'émission des prévisions et disponibilité des observations (D19).

- Date limite des données (`cutoff_date`, minuit local) : seules les observations des dates locales
  strictement antérieures sont disponibles à l'émission. Avec `data_latency_days = 1` (hypothèse J-1, à
  vérifier), une émission le jour J dispose des données jusqu'à J-1 inclus ; si l'émission précède
  `publication_hour_local`, le lot du jour n'est pas encore publié (un jour de moins).
- Prévision initiale (A) : émise `annual_issue_offset_days` jours avant le lundi de la semaine ISO 1 de
  l'année cible, à `hour_local`. Elle n'utilise aucune observation de l'année cible.
- Révisions (B, C) : une émission par semaine de l'année cible, le jour `weekday` à `hour_local`.
- Cibles d'une émission : semaines ISO de l'année cible dont aucune observation n'est disponible
  (lundi >= date limite), limitées à `revision_horizon_weeks` si renseigné.
- Horizon (semaines) : écart entre la semaine cible et la semaine contenant le dernier jour disponible ;
  h = 1 désigne la semaine qui suit immédiatement les dernières données.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd

from periph.config import IssuanceConfig

DAY = pd.Timedelta(days=1)


@dataclass(frozen=True)
class Issue:
    """Une émission de prévision."""

    kind: str                       # annual | weekly
    target_iso_year: int
    issue_local: pd.Timestamp       # heure locale naïve
    issue_utc: pd.Timestamp
    cutoff_date: pd.Timestamp       # minuit local (naïf) : données des dates < cutoff_date disponibles
    cutoff_utc: pd.Timestamp
    sequence: int                   # 0 = prévision initiale ; 1.. = n° de l'émission hebdomadaire dans l'année

    @property
    def issue_id(self) -> str:
        return f"{self.target_iso_year}-{self.kind}-{self.issue_local:%Y%m%dT%H%M}"


def data_cutoff(issue_local: pd.Timestamp, cfg: IssuanceConfig) -> pd.Timestamp:
    """Minuit local séparant données disponibles et non disponibles à une émission."""
    day = issue_local.normalize() - (cfg.data_latency_days - 1) * DAY
    if issue_local.hour < cfg.publication_hour_local:
        day -= DAY
    return day


def make_issue(kind: str, year: int, issue_local: pd.Timestamp, sequence: int, cfg: IssuanceConfig,
               timezone: str) -> Issue:
    cutoff = data_cutoff(issue_local, cfg)
    return Issue(kind, year, issue_local, issue_local.tz_localize(timezone, nonexistent="shift_forward",
                                                                   ambiguous=False).tz_convert("UTC"),
                 cutoff, cutoff.tz_localize(timezone).tz_convert("UTC"), sequence)


def annual_issue(year: int, cfg: IssuanceConfig, timezone: str) -> Issue:
    """Émission de la prévision initiale de l'année ISO `year`."""
    monday = pd.Timestamp(dt.date.fromisocalendar(year, 1, 1))
    local = monday + cfg.annual_issue_offset_days * DAY + pd.Timedelta(hours=cfg.hour_local)
    issue = make_issue("annual", year, local, 0, cfg, timezone)
    if issue.cutoff_date > monday:
        raise ValueError(f"Prévision initiale {year} : données de l'année cible disponibles (cutoff {issue.cutoff_date})")
    return issue


def weekly_issues(year: int, year_weeks: pd.DataFrame, cfg: IssuanceConfig, timezone: str) -> list[Issue]:
    """Émissions hebdomadaires de l'année cible (une par semaine ISO de l'année)."""
    out = []
    for i, ws in enumerate(pd.DatetimeIndex(year_weeks["week_start"])):
        local = ws + cfg.weekday * DAY + pd.Timedelta(hours=cfg.hour_local)
        out.append(make_issue("weekly", year, local, i + 1, cfg, timezone))
    return out


def target_weeks(issue: Issue, year_weeks: pd.DataFrame, horizon_limit: int | None) -> pd.DataFrame:
    """Semaines cibles d'une émission, avec horizon (semaines) et délai (jours depuis la date limite)."""
    ws = pd.DatetimeIndex(year_weeks["week_start"])
    last_day = issue.cutoff_date - DAY
    last_monday = last_day - pd.Timedelta(days=last_day.weekday())
    horizon = np.asarray((ws - last_monday).days // 7, dtype=np.int16)
    keep = np.asarray(ws >= issue.cutoff_date)
    if horizon_limit is not None:
        keep &= horizon <= horizon_limit
    out = year_weeks.loc[keep].copy()
    out["horizon_weeks"] = horizon[keep]
    out["lead_days"] = np.asarray((ws[keep] - issue.cutoff_date).days, dtype=np.int16)
    return out.reset_index(drop=True)


def completed_weeks_mask(week_start: pd.Series | pd.DatetimeIndex, cutoff_date: pd.Timestamp) -> np.ndarray:
    """Semaines entièrement disponibles à la date limite (dimanche < date limite)."""
    return np.asarray(pd.DatetimeIndex(week_start) + 7 * DAY <= cutoff_date)
