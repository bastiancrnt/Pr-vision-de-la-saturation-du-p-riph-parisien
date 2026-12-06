"""Diagnostic du fuseau horaire : briques testées sur données synthétiques."""
import datetime as dt

import numpy as np
import pandas as pd

from periph.analysis import timezone_diagnostic as tzd


def test_transition_dates():
    tr = tzd.dst_transitions([2024, 2025])
    assert list(tr["date"].dt.date) == [dt.date(2024, 3, 31), dt.date(2024, 10, 27),
                                        dt.date(2025, 3, 30), dt.date(2025, 10, 26)]


def test_best_shift_recovers_known_shift():
    h = np.arange(24, dtype=float)
    base = 10 + 15 * np.exp(-((h - 8) ** 2) / 4) + 18 * np.exp(-((h - 18) ** 2) / 5)
    shifted = 10 + 15 * np.exp(-((h - 7) ** 2) / 4) + 18 * np.exp(-((h - 17) ** 2) / 5)
    s, ratio = tzd.best_shift(base, shifted)
    assert abs(s + 1) <= 0.1 and ratio < 0.1
    assert tzd.best_shift(base, base)[0] == 0
    assert tzd.classify_shift(-0.95) == "about_-1h" and tzd.classify_shift(0.1) == "about_0h"


def test_dst_rule_impact_end_vs_start():
    """Source à 24 créneaux locaux : le créneau double d'octobre (début 02:00) est vide ;
    localiser la fin d'intervalle exclut à tort l'heure réelle [01:00, 02:00)."""
    day = pd.Timestamp("2024-10-27")
    starts = day + pd.to_timedelta(np.arange(24), unit="h")
    k = np.where(starts.hour == 2, np.nan, 20.0)
    obs = pd.DataFrame({"iu_ac": 1, "direction": "PI", "start_naive": starts, "k": k, "q": k, "etat_barre": 1.0})
    tr = tzd.dst_transitions([2024])
    imp = tzd.dst_rule_impact(obs, tr).set_index(["localized_bound", "flag"])
    assert imp.loc[("end_t_1h", "ambiguous"), "n_rows_k_filled"] == 1
    assert imp.loc[("start", "ambiguous"), "n_rows_k_filled"] == 0
    s = tzd.transition_day_structure(obs, tr[tr["kind"] == "autumn"], reference_offsets_days=())
    assert s["distinct_hours_per_segment_median"].iloc[0] == 24 and s["duplicate_keys"].iloc[0] == 0
