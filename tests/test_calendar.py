import datetime as dt

import pandas as pd

from periph.features.calendar import (back_to_school_days, build_daily_calendar, easter_sunday,
                                      french_public_holidays, hourly_calendar_features, vacation_week_categories)


def periods(*pairs):
    return pd.DataFrame([{"Description": f"V{i}", "debut": pd.Timestamp(a), "fin": pd.Timestamp(b)}
                         for i, (a, b) in enumerate(pairs)])


EMPTY = pd.DataFrame(columns=["Description", "debut", "fin"])


def test_easter_and_mobile_holidays():
    assert easter_sunday(2024) == dt.date(2024, 3, 31)
    assert easter_sunday(2025) == dt.date(2025, 4, 20)
    h = french_public_holidays([2024]).set_index("date")["holiday_name"]
    assert h[pd.Timestamp("2024-04-01")] == "Lundi de Pâques"
    assert h[pd.Timestamp("2024-05-09")] == "Ascension"
    assert h[pd.Timestamp("2024-05-20")] == "Lundi de Pentecôte"
    assert len(h) == 11


def test_bridge_days():
    hol = french_public_holidays([2024])
    cal, _ = build_daily_calendar(dt.date(2024, 5, 1), dt.date(2024, 5, 31), hol, EMPTY, EMPTY, EMPTY, 1)
    cal = cal.set_index("date")
    assert cal.loc["2024-05-10", "is_bridge_day"]          # vendredi après l'Ascension (jeudi)
    assert not cal.loc["2024-05-09", "is_bridge_day"]      # le férié lui-même n'est pas un pont
    assert cal.loc["2024-05-08", "is_holiday"] and cal.loc["2024-05-07", "is_day_before_holiday"]


def week_categories(per):
    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    cat, eff, conflicts, _ = vacation_week_categories(dates, per, EMPTY)
    return pd.Series(cat, index=dates), pd.Series(eff, index=dates)


def test_two_week_vacation_categories():
    # Vacances du samedi 2024-02-10 au lundi 2024-02-26 (reprise).
    cat, eff = week_categories(periods(("2024-02-10", "2024-02-26")))
    assert cat["2024-02-05"] == "pre_vacances"
    assert cat["2024-02-12"] == "vacances_debut"
    assert cat["2024-02-19"] == "vacances_fin"
    assert cat["2024-02-26"] == "rentree"
    assert eff["2024-02-10"] and eff["2024-02-25"] and not eff["2024-02-26"]


def test_one_week_vacation_is_last_week_only():
    cat, _ = week_categories(periods(("2024-02-10", "2024-02-19")))
    assert cat["2024-02-12"] == "vacances_fin"            # première ET dernière : vacances_fin prioritaire
    assert "vacances_debut" not in set(cat)


def test_three_week_vacation_has_intermediate_week():
    cat, _ = week_categories(periods(("2024-07-06", "2024-07-29")))
    assert [cat[d] for d in ("2024-07-08", "2024-07-15", "2024-07-22", "2024-07-29")] == \
        ["vacances_debut", "vacances", "vacances_fin", "rentree"]


def test_back_to_school_on_tuesday_covers_monday_and_tuesday():
    dates = pd.date_range("2024-08-26", "2024-09-08", freq="D")
    flag = pd.Series(back_to_school_days(dates, periods(("2024-07-06", "2024-09-03")), 1), index=dates)
    assert flag[flag].index.strftime("%Y-%m-%d").tolist() == ["2024-09-02", "2024-09-03"]


def test_back_to_school_on_monday_covers_monday_only():
    dates = pd.date_range("2024-08-26", "2024-09-08", freq="D")
    flag = pd.Series(back_to_school_days(dates, periods(("2024-07-06", "2024-09-02")), 1), index=dates)
    assert flag[flag].index.strftime("%Y-%m-%d").tolist() == ["2024-09-02"]


def test_hourly_features_use_local_time_across_dst():
    hol = french_public_holidays([2024])
    daily, _ = build_daily_calendar(dt.date(2024, 3, 30), dt.date(2024, 4, 2), hol, EMPTY, EMPTY, EMPTY, 1)
    utc = pd.date_range("2024-03-31 00:00", periods=3, freq="h", tz="UTC")  # 01h CET, 03h CEST, 04h CEST
    feats = hourly_calendar_features(utc.tz_convert("Europe/Paris").tz_localize(None), daily)
    assert feats["hour_local"].tolist() == [1, 3, 4]
