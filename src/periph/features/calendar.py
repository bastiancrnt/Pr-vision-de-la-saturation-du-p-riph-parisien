"""Variables calendaires (toutes connues à l'avance : utilisables quel que soit l'horizon).

- Jours fériés : calculés à partir des règles du calendrier civil français (dates fixes + fêtes mobiles
  dérivées de Pâques). Le fichier open data des fériés, s'il est fourni, sert de contrôle croisé.
- Ponts : jour ouvré isolé entre un férié et le week-end (lundi avant un mardi férié, vendredi après un
  jeudi férié). Pont de l'Ascension scolaire : lu dans le fichier des vacances.
- Vacances scolaires (D8) : une catégorie par semaine ISO (normale, pre_vacances, vacances_debut,
  vacances, vacances_fin, rentree) et un indicateur journalier de vacances effectives. Vacances courtes :
  une semaine unique est `vacances_fin` (prioritaire sur `vacances_debut`) ; deux semaines donnent
  `vacances_debut` puis `vacances_fin`.
- Rentrée : en plus de la semaine `rentree` (D8), `is_back_to_school_day` marque le jour de reprise et
  jusqu'à `calendar.back_to_school_days_before` jours ouvrés précédents de la même semaine (reprise un
  mardi -> lundi et mardi).
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

VACATION_CATEGORIES = ["normale", "pre_vacances", "vacances_debut", "vacances", "vacances_fin", "rentree"]
VACATION_PRIORITY = {"normale": 0, "pre_vacances": 1, "rentree": 2, "vacances": 3, "vacances_debut": 4,
                     "vacances_fin": 5}
WEEK = pd.Timedelta(days=7)


# --------------------------------------------------------------------------- jours fériés
def easter_sunday(year: int) -> dt.date:
    """Dimanche de Pâques (calendrier grégorien, algorithme de Meeus/Jones/Butcher)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month = (h + m - 7 * n + 114) // 31
    day = (h + m - 7 * n + 114) % 31 + 1
    return dt.date(year, month, day)


def french_public_holidays(years: range | list[int]) -> pd.DataFrame:
    """Jours fériés légaux de France métropolitaine (hors Alsace-Moselle)."""
    rows = []
    for y in years:
        easter = easter_sunday(y)
        fixed = {(1, 1): "Jour de l'an", (5, 1): "Fête du travail", (5, 8): "Victoire 1945",
                 (7, 14): "Fête nationale", (8, 15): "Assomption", (11, 1): "Toussaint",
                 (11, 11): "Armistice 1918", (12, 25): "Noël"}
        rows += [(dt.date(y, m, d), name) for (m, d), name in fixed.items()]
        rows += [(easter + dt.timedelta(days=1), "Lundi de Pâques"),
                 (easter + dt.timedelta(days=39), "Ascension"),
                 (easter + dt.timedelta(days=50), "Lundi de Pentecôte")]
    out = pd.DataFrame(rows, columns=["date", "holiday_name"])
    out["date"] = pd.to_datetime(out["date"])
    return out.sort_values("date").reset_index(drop=True)


def compare_with_reference(computed: pd.DataFrame, reference_path: Path) -> pd.DataFrame:
    """Écarts entre fériés calculés et fichier de référence, sur les années communes."""
    ref = pd.read_csv(reference_path, dtype=str, encoding="utf-8-sig")
    ref_dates = pd.to_datetime(ref["Date"].str.strip(), format="%Y-%m-%d", errors="coerce").dropna()
    years = set(ref_dates.dt.year) & set(computed["date"].dt.year)
    a = set(computed.loc[computed["date"].dt.year.isin(years), "date"])
    b = set(ref_dates[ref_dates.dt.year.isin(years)])
    rows = [{"date": d, "issue": "computed_only"} for d in sorted(a - b)]
    rows += [{"date": d, "issue": "reference_only"} for d in sorted(b - a)]
    return pd.DataFrame(rows, columns=["date", "issue"])


# --------------------------------------------------------------------------- vacances (D8)
def civil_date(s: pd.Series) -> pd.Series:
    """Date civile locale : partie AAAA-MM-JJ de la chaîne ISO, décalage ignoré (pas de conversion)."""
    return pd.to_datetime(s.astype("string").str.strip().str[:10], format="%Y-%m-%d", errors="coerce")


def load_vacation_periods(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(périodes complètes hors ponts de l'Ascension, ponts de l'Ascension, périodes sans fin)."""
    raw = pd.read_csv(path, sep=",", dtype=str, encoding="utf-8-sig")
    raw["debut"] = civil_date(raw["Date de début"])
    raw["fin"] = civil_date(raw["Date de fin"])
    asc = raw["Description"].str.contains("ascension", case=False, na=False)
    incomplete = raw[~asc & (raw["debut"].isna() | raw["fin"].isna())]
    periods = raw[~asc & raw["debut"].notna() & raw["fin"].notna()].reset_index(drop=True)
    return periods, raw[asc].reset_index(drop=True), incomplete.reset_index(drop=True)


def _first_monday(d: pd.Timestamp) -> pd.Timestamp:
    """Premier lundi >= d."""
    return d + pd.Timedelta(days=(7 - d.weekday()) % 7)


def vacation_week_categories(dates: pd.DatetimeIndex, periods: pd.DataFrame, incomplete: pd.DataFrame
                             ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, list[str]]:
    """Catégorie hebdomadaire (D8), vacances effectives, conflits d'attribution et chevauchements.

    Date de début incluse, date de fin = jour de reprise (exclu des vacances effectives).
    """
    mondays = dates - pd.to_timedelta(dates.day_of_week, unit="D")
    candidates: dict[pd.Timestamp, list[tuple[str, str]]] = {}

    def propose(monday: pd.Timestamp, label: str, source: str) -> None:
        candidates.setdefault(monday, []).append((label, source))

    effective = np.zeros(len(dates), dtype=bool)
    for _, p in periods.iterrows():
        deb, fin = p["debut"], p["fin"]
        src = f"{p['Description']} ({deb.date()} -> {fin.date()})"
        effective |= np.asarray((dates >= deb) & (dates < fin))
        m1 = _first_monday(deb)
        r = fin - pd.Timedelta(days=fin.weekday())          # lundi de la semaine ISO de reprise
        propose(m1 - WEEK, "pre_vacances", src)
        vac_weeks = list(pd.date_range(m1, r - WEEK, freq="7D")) if m1 < r else []
        for i, m in enumerate(vac_weeks):
            label = "vacances_fin" if i == len(vac_weeks) - 1 else ("vacances_debut" if i == 0 else "vacances")
            propose(m, label, src)
        propose(r, "rentree", src)
    for _, p in incomplete.iterrows():                       # sans fin connue : seule la pré-période est datable
        if pd.notna(p["debut"]):
            propose(_first_monday(p["debut"]) - WEEK, "pre_vacances", f"{p['Description']} (sans fin)")

    week_cat, conflicts = {}, []
    for m, cands in candidates.items():
        best = max(cands, key=lambda t: VACATION_PRIORITY[t[0]])[0]
        week_cat[m] = best
        if len({lab for lab, _ in cands}) > 1:
            y, w, _ = m.isocalendar()
            conflicts.append({"iso_week": f"{y}-W{w:02d}", "candidates": " | ".join(f"{l} [{s}]" for l, s in cands),
                              "kept": best})
    categories = pd.Series(mondays).map(week_cat).astype(object).where(lambda c: c.notna(), "normale").to_numpy()

    overlaps = []
    v = periods.sort_values("debut").reset_index(drop=True)
    for i in range(len(v)):
        for j in range(i + 1, len(v)):
            if v.loc[j, "debut"] < v.loc[i, "fin"] and v.loc[i, "debut"] < v.loc[j, "fin"]:
                overlaps.append(f"{v.loc[i, 'Description']} ({v.loc[i, 'debut'].date()} -> {v.loc[i, 'fin'].date()}) "
                                f"/ {v.loc[j, 'Description']} ({v.loc[j, 'debut'].date()} -> {v.loc[j, 'fin'].date()})")
    return categories, effective, pd.DataFrame(conflicts, columns=["iso_week", "candidates", "kept"]), overlaps


def back_to_school_days(dates: pd.DatetimeIndex, periods: pd.DataFrame, days_before: int) -> np.ndarray:
    """Jour de reprise et jusqu'à `days_before` jours ouvrés (lun-ven) précédents de la même semaine ISO."""
    flag = np.zeros(len(dates), dtype=bool)
    for fin in periods["fin"].dropna().unique():
        fin = pd.Timestamp(fin)
        monday = fin - pd.Timedelta(days=fin.weekday())
        lo = max(monday, fin - pd.Timedelta(days=days_before))
        flag |= np.asarray((dates >= lo) & (dates <= fin) & (dates.day_of_week < 5))
    return flag


# --------------------------------------------------------------------------- assemblage
def build_daily_calendar(start: dt.date, end: dt.date, holidays: pd.DataFrame, periods: pd.DataFrame,
                         incomplete: pd.DataFrame, ascension: pd.DataFrame, back_to_school_days_before: int
                         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calendrier journalier [start, end] (dates locales) et table des conflits d'attribution."""
    dates = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
    hol = holidays.drop_duplicates("date").set_index("date")["holiday_name"]
    is_hol = dates.isin(hol.index)
    dow = dates.day_of_week
    prev_hol = pd.Index(dates - pd.Timedelta(days=1)).isin(hol.index)
    next_hol = pd.Index(dates + pd.Timedelta(days=1)).isin(hol.index)
    bridge = ((dow == 0) & next_hol) | ((dow == 4) & prev_hol)   # lundi avant mardi férié, vendredi après jeudi férié
    cat, effective, conflicts, _ = vacation_week_categories(dates, periods, incomplete)
    school_bridge = np.zeros(len(dates), dtype=bool)
    for _, p in ascension.iterrows():
        if pd.notna(p["debut"]) and pd.notna(p["fin"]):
            school_bridge |= np.asarray((dates >= p["debut"]) & (dates < p["fin"]) & (dow < 5))
    iso = dates.isocalendar()
    cal = pd.DataFrame({
        "date": dates,
        "dow": dow.astype(np.int8),
        "is_weekend": dow >= 5,
        "month": dates.month.astype(np.int8),
        "day_of_year": dates.day_of_year.astype(np.int16),
        "iso_year": iso["year"].to_numpy().astype(np.int16),
        "iso_week": iso["week"].to_numpy().astype(np.int8),
        "is_holiday": is_hol,
        "holiday_name": hol.reindex(dates).to_numpy(),
        "is_bridge_day": bridge & ~is_hol,
        "is_day_before_holiday": next_hol & ~is_hol,
        "is_day_after_holiday": prev_hol & ~is_hol,
        "is_school_bridge": school_bridge,
        "vacation_week_category": pd.Categorical(cat, categories=VACATION_CATEGORIES),
        "is_vacation_day": effective,
        "is_back_to_school_day": back_to_school_days(dates, periods, back_to_school_days_before),
    })
    return cal, conflicts


def hourly_calendar_features(times_local: pd.DatetimeIndex, daily: pd.DataFrame) -> pd.DataFrame:
    """Variables calendaires d'heures locales données (début d'intervalle), jointes au calendrier journalier."""
    days = times_local.normalize()
    pos = pd.Index(daily["date"]).get_indexer(days)
    if (pos < 0).any():
        missing = days[pos < 0].unique()[:5]
        raise ValueError(f"Calendrier journalier incomplet : dates absentes {list(missing)}")
    d = daily.iloc[pos].reset_index(drop=True)
    hour = times_local.hour.to_numpy()
    doy = d["day_of_year"].to_numpy()
    out = pd.DataFrame({
        "hour_local": hour.astype(np.int8),
        "dow_local": d["dow"].to_numpy(),
        "is_weekend": d["is_weekend"].to_numpy(),
        "month": d["month"].to_numpy(),
        "hour_sin": np.sin(2 * np.pi * hour / 24).astype(np.float32),
        "hour_cos": np.cos(2 * np.pi * hour / 24).astype(np.float32),
        "dow_sin": np.sin(2 * np.pi * d["dow"].to_numpy() / 7).astype(np.float32),
        "dow_cos": np.cos(2 * np.pi * d["dow"].to_numpy() / 7).astype(np.float32),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25).astype(np.float32),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25).astype(np.float32),
        "is_holiday": d["is_holiday"].to_numpy(),
        "is_bridge_day": d["is_bridge_day"].to_numpy(),
        "is_day_before_holiday": d["is_day_before_holiday"].to_numpy(),
        "is_day_after_holiday": d["is_day_after_holiday"].to_numpy(),
        "is_school_bridge": d["is_school_bridge"].to_numpy(),
        "vacation_week_category": d["vacation_week_category"].to_numpy(),
        "is_vacation_day": d["is_vacation_day"].to_numpy(),
        "is_back_to_school_day": d["is_back_to_school_day"].to_numpy(),
    })
    out["vacation_week_category"] = pd.Categorical(out["vacation_week_category"], categories=VACATION_CATEGORIES)
    return out
