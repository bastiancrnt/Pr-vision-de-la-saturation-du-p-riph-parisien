"""Diagnostic de la convention horaire de `t_1h` (UTC, heure légale locale ou décalage fixe).

Deux familles d'indices, à ne pas confondre :
1. Structure des horodatages (preuve quasi directe) : une horloge légale locale stockée sans fuseau
   produit, le jour du passage à l'heure d'été, 23 heures distinctes (une heure locale n'existe pas) et,
   le jour du passage à l'heure d'hiver, 25 mesures pour 24 libellés (une heure répétée : doublon ou
   fusion). Une horloge à décalage fixe (UTC, UTC+1…) produit 24 heures distinctes tous les jours.
2. Comportement (indice statistique) : la circulation suit l'horloge légale. Si les horodates sont à
   décalage fixe, le profil horaire se décale d'environ -1 h au printemps et +1 h à l'automne, en heures
   de l'horodate brute ; si elles sont en heure légale, il ne bouge pas. Le décalage est mesuré sur des
   jours comparables (mardi-jeudi ouvrés, hors vacances et fériés) avant / après chaque changement, et
   comparé à des dates « placebo » sans changement d'heure.

Toutes les heures sont celles de l'horodate brute naïve, en DÉBUT d'intervalle (t_1h - 1 h).
Les fonctions travaillent sur des tables déjà agrégées (jour x heure) : aucune donnée brute volumineuse
n'est conservée en mémoire plus que nécessaire.
"""
from __future__ import annotations

import datetime as dt
import re

import numpy as np
import pandas as pd

TRANSITION_KINDS = ("spring", "autumn")
EXPECTED_SHIFT_IF_FIXED_OFFSET = {"spring": -1.0, "autumn": 1.0}


# --------------------------------------------------------------------------- dates
def last_sunday(year: int, month: int) -> dt.date:
    """Dernier dimanche du mois (règle européenne des changements d'heure)."""
    d = dt.date(year, month + 1, 1) - dt.timedelta(days=1) if month < 12 else dt.date(year, 12, 31)
    return d - dt.timedelta(days=(d.weekday() - 6) % 7)


def dst_transitions(years: list[int], timezone: str = "Europe/Paris") -> pd.DataFrame:
    """Dates des changements d'heure, vérifiées contre la base de fuseaux (offset veille != lendemain)."""
    rows = []
    for y in years:
        for kind, month in (("spring", 3), ("autumn", 10)):
            d = last_sunday(y, month)
            before = pd.Timestamp(d - dt.timedelta(days=1)).tz_localize(timezone).utcoffset()
            after = pd.Timestamp(d + dt.timedelta(days=1)).tz_localize(timezone).utcoffset()
            if before == after:
                raise ValueError(f"{d} n'est pas un changement d'heure dans {timezone}")
            rows.append({"year": y, "kind": kind, "date": pd.Timestamp(d)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- format brut
def timestamp_format_summary(values: pd.Series) -> pd.DataFrame:
    """Motifs des chaînes `t_1h` (chiffres remplacés par 9), avec effectifs et exemples de bornes."""
    s = values.astype("string")
    if isinstance(values.dtype, pd.CategoricalDtype):
        counts = values.value_counts(dropna=False)
        cats = pd.Series(counts.index.astype("string"), index=range(len(counts)))
        n = counts.to_numpy()
    else:
        counts = s.value_counts(dropna=False)
        cats, n = pd.Series(counts.index, index=range(len(counts))), counts.to_numpy()
    pattern = cats.fillna("<null>").map(lambda x: re.sub(r"\d", "9", x))
    df = pd.DataFrame({"pattern": pattern, "n": n, "value": cats})
    out = df.groupby("pattern").agg(n_rows=("n", "sum"), first=("value", "min"), last=("value", "max")).reset_index()
    out["has_offset"] = out["pattern"].str.contains(r"(?:[+-]99:?99|Z)$", regex=True)
    out["has_T_separator"] = out["pattern"].str.contains("T", regex=False)
    return out.sort_values("n_rows", ascending=False).reset_index(drop=True)


def parse_naive(values: pd.Series) -> pd.Series:
    """Horodate naïve (sans fuseau) ; NaT si non conforme. Rapide sur une catégorielle."""
    if isinstance(values.dtype, pd.CategoricalDtype):
        cats = pd.to_datetime(pd.Series(values.cat.categories.astype("string")), format="%Y-%m-%d %H:%M:%S",
                              errors="coerce")
        codes = values.cat.codes.to_numpy()
        out = pd.DatetimeIndex(cats).take(np.maximum(codes, 0)).to_numpy().copy()
        out[codes < 0] = np.datetime64("NaT")
        return pd.Series(out, index=values.index)
    return pd.to_datetime(values.astype("string"), format="%Y-%m-%d %H:%M:%S", errors="coerce")


# --------------------------------------------------------------------------- structure des jours de changement
def transition_day_structure(obs: pd.DataFrame, transitions: pd.DataFrame, reference_offsets_days=(-7, 7)
                             ) -> pd.DataFrame:
    """Par changement d'heure, sens et jour (jour J et jours de référence J±7) :
    lignes par tronçon, heures distinctes, heures absentes / répétées, doublons identiques / contradictoires.

    `obs` : colonnes iu_ac, direction, start_naive (t_1h - 1 h), k, q, etat_barre.
    """
    rows = []
    day = obs["start_naive"].dt.normalize()
    for tr in transitions.itertuples(index=False):
        for off in (0,) + tuple(reference_offsets_days):
            d = tr.date + pd.Timedelta(days=off)
            sub = obs[day == d]
            for direction, g in sub.groupby("direction", observed=True):
                per_seg = g.groupby("iu_ac", observed=True)["start_naive"].agg(["size", "nunique"])
                hours = g["start_naive"].dt.hour
                seg_per_hour = g.assign(h=hours).groupby("h")["iu_ac"].nunique().reindex(range(24), fill_value=0)
                key = g[["iu_ac", "start_naive"]]
                dup = key.duplicated(keep=False)
                dg = g[dup]
                n_contra = 0
                if len(dg):
                    n_contra = int((dg.groupby(["iu_ac", "start_naive"], observed=True)[["k", "q", "etat_barre"]]
                                    .nunique(dropna=False) > 1).any(axis=1).sum())
                n_seg = int(per_seg.shape[0])
                rows.append({
                    "year": tr.year, "kind": tr.kind, "transition_date": tr.date.date(), "day_offset": off,
                    "date": d.date(), "direction": direction, "n_segments": n_seg,
                    "rows_per_segment_median": float(per_seg["size"].median()) if n_seg else np.nan,
                    "distinct_hours_per_segment_median": float(per_seg["nunique"].median()) if n_seg else np.nan,
                    "share_segments_24_distinct_hours": float((per_seg["nunique"] == 24).mean()) if n_seg else np.nan,
                    "hours_missing_for_most_segments": ",".join(str(h) for h in seg_per_hour.index
                                                                if seg_per_hour[h] < 0.5 * max(n_seg, 1)),
                    "duplicate_keys": int(key[dup].drop_duplicates().shape[0]),
                    "duplicate_keys_contradictory": n_contra,
                    "duplicate_hours": ",".join(sorted({str(h) for h in dg["start_naive"].dt.hour.unique()})),
                })
    return pd.DataFrame(rows)


def transition_hour_ratios(obs: pd.DataFrame, transitions: pd.DataFrame, hours: range = range(0, 6),
                           reference_offsets_days=(-7, 7)) -> pd.DataFrame:
    """Valeurs des heures nocturnes du jour J rapportées aux mêmes heures de J±7 (mêmes jours de semaine).

    Discrimine les cas « 24 créneaux par jour » : si deux heures réelles sont fusionnées à l'automne, le
    débit `q` de l'heure concernée double (somme) ; une heure printanière inexistante mais présente est
    vide, nulle ou recopiée. Ratios médians par tronçon ; parts de k et q manquants.
    """
    rows = []
    day = obs["start_naive"].dt.normalize()
    hour = obs["start_naive"].dt.hour
    for tr in transitions.itertuples(index=False):
        refs = [tr.date + pd.Timedelta(days=o) for o in reference_offsets_days]
        sel = day.isin([tr.date] + refs) & hour.isin(list(hours))
        sub = obs[sel].assign(is_j=(day[sel] == tr.date).to_numpy(), hour=hour[sel].to_numpy())
        sub = sub.drop_duplicates(["iu_ac", "start_naive"])
        for direction, g in sub.groupby("direction", observed=True):
            j = g[g["is_j"]].set_index(["iu_ac", "hour"])
            r = g[~g["is_j"]].groupby(["iu_ac", "hour"], observed=True)[["q", "k"]].mean()
            both = j[["q", "k"]].join(r, rsuffix="_ref", how="inner")
            for h in hours:
                bh = both.xs(h, level="hour") if h in both.index.get_level_values("hour") else both.iloc[:0]
                jh = j.xs(h, level="hour") if h in j.index.get_level_values("hour") else j.iloc[:0]
                with np.errstate(divide="ignore", invalid="ignore"):
                    rq = (bh["q"] / bh["q_ref"]).replace([np.inf, -np.inf], np.nan)
                    rk = (bh["k"] / bh["k_ref"]).replace([np.inf, -np.inf], np.nan)
                rows.append({"year": tr.year, "kind": tr.kind, "direction": direction, "hour_start": h,
                             "n_segments": len(jh), "q_ratio_median": float(rq.median()),
                             "k_ratio_median": float(rk.median()),
                             "share_q_missing": float(jh["q"].isna().mean()) if len(jh) else np.nan,
                             "share_k_missing": float(jh["k"].isna().mean()) if len(jh) else np.nan})
    return pd.DataFrame(rows)


def dst_rule_impact(obs: pd.DataFrame, transitions: pd.DataFrame, timezone: str = "Europe/Paris") -> pd.DataFrame:
    """Lignes inexistantes / ambiguës selon que l'on localise la FIN (t_1h, règle actuelle de l'ingestion)
    ou le DÉBUT (t_1h - 1 h) de l'intervalle, avec le nombre de k renseignés concernés."""
    day = obs["start_naive"].dt.normalize()
    sub = obs[day.isin(list(transitions["date"])) | (obs["start_naive"] + pd.Timedelta(hours=1)).dt.normalize()
              .isin(list(transitions["date"]))]
    rows = []
    for anchor, ts in (("end_t_1h", sub["start_naive"] + pd.Timedelta(hours=1)), ("start", sub["start_naive"])):
        idx = pd.DatetimeIndex(ts)
        nat = idx.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT").isna()
        dst = idx.tz_localize(timezone, ambiguous=np.ones(len(idx), bool), nonexistent="NaT").isna()
        for label, mask in (("nonexistent", dst), ("ambiguous", nat & ~dst)):
            m = np.asarray(mask)
            rows.append({"localized_bound": anchor, "flag": label, "n_rows": int(m.sum()),
                         "n_rows_k_filled": int(np.isfinite(sub["k"].to_numpy()[m]).sum()),
                         "t_1h_hours": ",".join(sorted({f"{h:02d}:00" for h in (idx[m] + pd.Timedelta(hours=1 if anchor == "start" else 0)).hour}))})
    return pd.DataFrame(rows)


def duplicates_by_date(obs: pd.DataFrame, top: int = 15) -> pd.DataFrame:
    """Dates (heure de début naïve) concentrant les clés (iu_ac, t_1h) dupliquées."""
    dup = obs[obs.duplicated(["iu_ac", "start_naive"], keep="first")]
    if dup.empty:
        return pd.DataFrame(columns=["date", "n_duplicate_rows"])
    out = dup["start_naive"].dt.normalize().value_counts().rename_axis("date").reset_index(name="n_duplicate_rows")
    out["date"] = out["date"].dt.date
    return out.head(top)


# --------------------------------------------------------------------------- profils
def daily_hourly_means(obs: pd.DataFrame, by_segment: bool = False) -> pd.DataFrame:
    """Moyenne de k par (sens[, tronçon], jour, heure naïve de début) sur les observations valides."""
    keys = ["direction"] + (["iu_ac"] if by_segment else [])
    g = obs.assign(date=obs["start_naive"].dt.normalize(), hour=obs["start_naive"].dt.hour)
    return g.groupby(keys + ["date", "hour"], observed=True)["k"].mean().rename("k").reset_index()


def comparable_days(calendar: pd.DataFrame) -> pd.DatetimeIndex:
    """Mardi-jeudi ouvrés : ni férié, ni pont, ni veille/lendemain de férié, ni vacances scolaires."""
    c = calendar
    ok = (c["date"].dt.dayofweek.isin([1, 2, 3]) & ~c["is_holiday"] & ~c["is_bridge_day"]
          & ~c["is_day_before_holiday"] & ~c["is_day_after_holiday"] & ~c["is_vacation_day"]
          & ~c["is_school_bridge"])
    return pd.DatetimeIndex(c.loc[ok, "date"])


def mean_profile(daily: pd.DataFrame, days: pd.DatetimeIndex, min_coverage: float = 1.0) -> np.ndarray:
    """Profil horaire moyen (24 valeurs) sur les jours donnés ; NaN si une heure manque."""
    sub = daily[daily["date"].isin(days)]
    wide = sub.pivot_table(index="date", columns="hour", values="k").reindex(columns=range(24))
    wide = wide[wide.notna().mean(axis=1) >= min_coverage]
    return wide.mean(axis=0).to_numpy(dtype="float64") if len(wide) else np.full(24, np.nan)


def _circular_interp(profile: np.ndarray, x: np.ndarray) -> np.ndarray:
    xp = np.arange(25)
    return np.interp(np.mod(x, 24), xp, np.append(profile, profile[0]))


def best_shift(before: np.ndarray, after: np.ndarray, max_shift: float = 3.0, step: float = 0.05
               ) -> tuple[float, float]:
    """Décalage s (heures) minimisant l'écart entre after(h) et before(h - s), profils centrés-réduits.

    s < 0 : la courbe « après » est en avance (plus tôt) en heures de l'horodate brute.
    Renvoie (s, rapport erreur(s) / erreur(0)).
    """
    if not (np.isfinite(before).all() and np.isfinite(after).all()):
        return np.nan, np.nan
    z = lambda p: (p - p.mean()) / p.std()  # noqa: E731
    b, a = z(before), z(after)
    h = np.arange(24, dtype="float64")
    shifts = np.arange(-max_shift, max_shift + step / 2, step)
    err = np.array([np.mean((a - _circular_interp(b, h - s)) ** 2) for s in shifts])
    i = int(np.argmin(err))
    e0 = err[np.argmin(np.abs(shifts))]
    return float(round(shifts[i], 2)), float(err[i] / e0) if e0 > 0 else np.nan


def crossing_time(profile: np.ndarray, lo_window: range, hi_window: range, rising: bool) -> float:
    """Heure (interpolée) où le profil franchit le milieu entre son minimum et son maximum locaux.

    Matin : minimum nocturne -> maximum matinal (montée). Soir : maximum vespéral -> minimum de nuit (descente).
    """
    if not np.isfinite(profile).all():
        return np.nan
    lo = min(lo_window, key=lambda h: profile[h % 24])
    hi = max(hi_window, key=lambda h: profile[h % 24])
    mid = (profile[lo % 24] + profile[hi % 24]) / 2
    seq = range(lo, hi + 1) if rising else range(hi, lo + 1 if lo > hi else lo + 25)
    hs = list(seq)
    for h0, h1 in zip(hs[:-1], hs[1:]):
        v0, v1 = profile[h0 % 24], profile[h1 % 24]
        if (v0 - mid) * (v1 - mid) <= 0 and v0 != v1:
            return float(h0 + (mid - v0) / (v1 - v0))
    return np.nan


def profile_indicators(profile: np.ndarray) -> dict[str, float]:
    """Repères horaires d'un profil (heures naïves de début d'intervalle)."""
    finite = np.isfinite(profile).all()
    return {
        "morning_rise_h": crossing_time(profile, range(1, 7), range(5, 12), rising=True),
        "evening_fall_h": crossing_time(profile, range(20, 28), range(15, 21), rising=False),
        "morning_peak_h": float(np.argmax(profile[5:12]) + 5) if finite else np.nan,
        "evening_peak_h": float(np.argmax(profile[15:21]) + 15) if finite else np.nan,
        "night_min_h": float(np.argmin(profile[0:8])) if finite else np.nan,
    }


def compare_around(daily: pd.DataFrame, center: pd.Timestamp, days_ok: pd.DatetimeIndex, window_days: int,
                   exclude_center_days: int = 1) -> dict[str, float]:
    """Compare les profils moyens des jours comparables avant / après une date."""
    before_days = days_ok[(days_ok < center - pd.Timedelta(days=exclude_center_days - 1))
                          & (days_ok >= center - pd.Timedelta(days=window_days))]
    after_days = days_ok[(days_ok > center + pd.Timedelta(days=exclude_center_days - 1))
                         & (days_ok <= center + pd.Timedelta(days=window_days))]
    pb, pa = mean_profile(daily, before_days), mean_profile(daily, after_days)
    shift, err_ratio = best_shift(pb, pa)
    ib, ia = profile_indicators(pb), profile_indicators(pa)
    out = {"n_days_before": len(before_days), "n_days_after": len(after_days), "shift_h": shift,
           "error_ratio_vs_no_shift": err_ratio}
    for k in ib:
        out[f"{k}_before"] = ib[k]
        out[f"{k}_after"] = ia[k]
        out[f"{k}_delta"] = ia[k] - ib[k]
    return out


def shift_table(daily: pd.DataFrame, transitions: pd.DataFrame, days_ok: pd.DatetimeIndex, window_days: int,
                placebo_offsets_days: tuple[int, ...]) -> pd.DataFrame:
    """Décalages mesurés aux changements d'heure (offset 0) et aux dates placebo, par sens."""
    rows = []
    for tr in transitions.itertuples(index=False):
        for off in (0,) + tuple(placebo_offsets_days):
            center = tr.date + pd.Timedelta(days=off)
            for direction, d in daily.groupby("direction", observed=True):
                r = compare_around(d, center, days_ok, window_days)
                rows.append({"year": tr.year, "kind": tr.kind, "placebo_offset_days": off,
                             "is_transition": off == 0, "center_date": center.date(), "direction": direction,
                             "expected_shift_if_fixed_offset": EXPECTED_SHIFT_IF_FIXED_OFFSET[tr.kind] if off == 0 else 0.0,
                             **r})
    return pd.DataFrame(rows)


def segment_shifts(daily_seg: pd.DataFrame, transitions: pd.DataFrame, days_ok: pd.DatetimeIndex,
                   window_days: int) -> pd.DataFrame:
    """Décalage par tronçon et par changement d'heure (même méthode que `shift_table`)."""
    rows = []
    for tr in transitions.itertuples(index=False):
        lo, hi = tr.date - pd.Timedelta(days=window_days), tr.date + pd.Timedelta(days=window_days)
        win = daily_seg[(daily_seg["date"] >= lo) & (daily_seg["date"] <= hi)]
        for (direction, seg), d in win.groupby(["direction", "iu_ac"], observed=True):
            r = compare_around(d, tr.date, days_ok, window_days)
            rows.append({"year": tr.year, "kind": tr.kind, "direction": direction, "iu_ac": int(seg),
                         "n_days_before": r["n_days_before"], "n_days_after": r["n_days_after"],
                         "shift_h": r["shift_h"]})
    return pd.DataFrame(rows)


def classify_shift(shift: float, tolerance: float = 0.35) -> str:
    """Lecture d'un décalage : 'about_-1h', 'about_+1h', 'about_0h' ou 'other'."""
    if not np.isfinite(shift):
        return "undetermined"
    for target, label in ((-1.0, "about_-1h"), (1.0, "about_+1h"), (0.0, "about_0h")):
        if abs(shift - target) <= tolerance:
            return label
    return "other"
