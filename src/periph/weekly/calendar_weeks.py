"""Semaines ISO : attributs journaliers et variables calendaires hebdomadaires (toutes connues à l'avance).

- Une semaine est identifiée par (année ISO, n° de semaine ISO), du lundi au dimanche (D8) ; une semaine
  qui chevauche deux années civiles appartient à son année ISO (celle de son jeudi). Les années de 53
  semaines sont traitées par la position relative `year_fraction` (aucune semaine 53 « fantôme »).
- Heures attendues : nombre réel d'heures locales (23 ou 25 les jours de changement d'heure).
- Type de jour : jour de semaine (`mon`…`sun`) ou `holiday` (férié, prioritaire).
- Les catégories de vacances (D8) proviennent du calendrier journalier : aucune reconstruction ici.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.features.calendar import VACATION_CATEGORIES
from periph.grid import HOUR

DOW_LABELS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
DAY_TYPES = DOW_LABELS + ["holiday"]
SEASON_OF_MONTH = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                   6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}


def local_day_hours(dates: pd.DatetimeIndex, timezone: str) -> np.ndarray:
    """Nombre d'heures réelles de chaque date locale (23, 24 ou 25)."""
    dates = pd.DatetimeIndex(dates).normalize()
    lo = dates.tz_localize(timezone)
    hi = (dates + pd.Timedelta(days=1)).tz_localize(timezone)
    return np.asarray((hi - lo) / HOUR, dtype=np.int16)


def day_attributes(daily: pd.DataFrame, timezone: str) -> pd.DataFrame:
    """Attributs journaliers servant aux désagrégations (clé `date`, date locale)."""
    dates = pd.DatetimeIndex(daily["date"])
    dow = daily["dow"].to_numpy()
    is_hol = daily["is_holiday"].to_numpy(bool)
    day_type = np.where(is_hol, "holiday", np.asarray(DOW_LABELS)[dow])
    return pd.DataFrame({
        "date": dates,
        "week_start": dates - pd.to_timedelta(dow, unit="D"),
        "iso_year": daily["iso_year"].to_numpy(),
        "iso_week": daily["iso_week"].to_numpy(),
        "dow": dow,
        "day_type": pd.Categorical(day_type, categories=DAY_TYPES),
        "is_holiday": is_hol,
        "is_bridge_day": daily["is_bridge_day"].to_numpy(bool),
        "is_school_bridge": daily["is_school_bridge"].to_numpy(bool),
        "is_vacation_day": daily["is_vacation_day"].to_numpy(bool),
        "vacation_week_category": pd.Categorical(daily["vacation_week_category"], categories=VACATION_CATEGORIES),
        "month": daily["month"].to_numpy(),
        "season": pd.Categorical(pd.Series(daily["month"]).map(SEASON_OF_MONTH),
                                 categories=["winter", "spring", "summer", "autumn"]),
        "n_hours": local_day_hours(dates, timezone),
    })


def iso_weeks_in_year(iso_year: np.ndarray) -> np.ndarray:
    """52 ou 53 : le 28 décembre appartient toujours à la dernière semaine ISO de son année."""
    return np.array([pd.Timestamp(int(y), 12, 28).isocalendar().week for y in iso_year], dtype=np.int16)


def week_table(days: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par semaine ISO complète (7 dates) du calendrier, avec ses variables calendaires."""
    d = days.assign(
        hol_weekday=days["is_holiday"] & (days["dow"] < 5),
        hol_weekend=days["is_holiday"] & (days["dow"] >= 5),
        hol_long_weekend=days["is_holiday"] & days["dow"].isin([0, 4]),
        hol_midweek=days["is_holiday"] & days["dow"].isin([1, 2, 3]),
        thursday_month=np.where(days["dow"] == 3, days["month"], 0),
        monday_month=np.where(days["dow"] == 0, days["month"], 0),
    )
    g = d.groupby("week_start", sort=True)
    weeks = pd.DataFrame({
        "iso_year": g["iso_year"].first(),
        "iso_week": g["iso_week"].first(),
        "n_days": g.size(),
        "n_hours_expected": g["n_hours"].sum(),
        "n_vacation_days": g["is_vacation_day"].sum(),
        "n_holidays": g["is_holiday"].sum(),
        "n_holidays_weekday": g["hol_weekday"].sum(),
        "n_holidays_weekend": g["hol_weekend"].sum(),
        "n_holidays_long_weekend": g["hol_long_weekend"].sum(),
        "n_holidays_midweek": g["hol_midweek"].sum(),
        "n_bridge_days": g["is_bridge_day"].sum(),
        "n_school_bridge_days": g["is_school_bridge"].sum(),
        "n_categories": g["vacation_week_category"].nunique(),
        "vacation_week_category": g["vacation_week_category"].first(),
        "month": g["thursday_month"].max(),
        "monday_month": g["monday_month"].max(),
    }).reset_index()
    weeks = weeks[weeks["n_days"] == 7].drop(columns="n_days").reset_index(drop=True)
    if (weeks["n_categories"] > 1).any():
        raise ValueError("Calendrier : une semaine ISO porte plusieurs catégories de vacances (D8)")
    month_of_day = days.set_index("date")["month"]
    weeks["days_in_first_month"] = [int((month_of_day.reindex(pd.date_range(ws, periods=7)) == m).sum())
                                    for ws, m in zip(weeks["week_start"], weeks["monday_month"])]
    weeks["week_end"] = weeks["week_start"] + pd.Timedelta(days=6)
    weeks["spans_two_years"] = weeks["week_start"].dt.year != weeks["week_end"].dt.year
    weeks["weeks_in_iso_year"] = iso_weeks_in_year(weeks["iso_year"].to_numpy())
    weeks["year_fraction"] = (weeks["iso_week"] - 0.5) / weeks["weeks_in_iso_year"]
    weeks["is_rentree"] = weeks["vacation_week_category"] == "rentree"
    weeks["vacation_week_category"] = pd.Categorical(weeks["vacation_week_category"], categories=VACATION_CATEGORIES)
    return weeks.drop(columns=["n_categories", "monday_month"])


def weeks_of_iso_year(weeks: pd.DataFrame, iso_year: int) -> pd.DataFrame:
    """Semaines d'une année ISO (52 ou 53), triées."""
    out = weeks[weeks["iso_year"] == iso_year].sort_values("week_start").reset_index(drop=True)
    expected = int(iso_weeks_in_year(np.array([iso_year]))[0])
    if len(out) != expected:
        raise ValueError(f"Année ISO {iso_year} : {len(out)} semaines au calendrier au lieu de {expected}")
    return out
