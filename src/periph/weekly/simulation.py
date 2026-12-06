"""Simulation chronologique du fonctionnement opérationnel sur une année cible de développement (D22).

Pour une année ISO cible et une approche spatiale :
1. émission de la prévision initiale A (avant l'année) ; ajustement des coefficients journaliers, parts
   spatiales et profils horaires sur les seules données antérieures à cette émission (figés pour l'année) ;
2. émissions hebdomadaires : les observations sont révélées au rythme de la date limite des données ;
   B corrige A, C produit une nouvelle prévision (réentraînement selon sa fréquence) ;
3. toutes les versions sont renvoyées (aucune n'en remplace une autre).
Les observations reconstruites ne servent jamais de vérité terrain (comparaisons sur `k_obs`).
Semaines utilisées (D23-D26, `training_policy`) : politique `legacy` (D19) ou `adaptive` (semaines admissibles
reconstruites ; la reconstruction d'une semaine n'utilise que des données antérieures à sa fin, elle est donc
disponible à toute émission dont la date limite suit la semaine, comme les observations elles-mêmes).
Module métier : aucune lecture ni écriture de fichier.
"""
from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from periph.config import WeeklyForecastConfig
from periph.disaggregation.chain import ShapeModel, build_shape, year_rows
from periph.disaggregation.daily import DAY_KEYS, daily_coefficient_rows, fit_daily_coefficients
from periph.disaggregation.hierarchy import HierarchicalTable, stability_table
from periph.disaggregation.hourly import fit_hourly_profiles, hourly_coefficient_rows
from periph.disaggregation.spatial import fit_spatial_shares, spatial_share_rows
from periph.modeling.splits import LeakageError
from periph.weekly.aggregation import CellData, TimeIndex
from periph.weekly.calendar_weeks import weeks_of_iso_year
from periph.weekly.issuance import Issue, annual_issue, completed_weeks_mask, target_weeks, weekly_issues
from periph.weekly.models import make_model
from periph.weekly.revision import correct, expand_variants
from periph.weekly.rolling import RollingForecaster
from periph.weekly.training_policy import build_policy_tables

log = logging.getLogger(__name__)

CALENDAR_COLUMNS = ["vacation_week_category", "n_vacation_days", "n_holidays", "n_holidays_weekday",
                    "n_holidays_weekend", "n_holidays_long_weekend", "n_holidays_midweek", "n_bridge_days",
                    "n_school_bridge_days", "is_rentree", "month", "days_in_first_month", "spans_two_years",
                    "weeks_in_iso_year", "year_fraction", "n_hours_expected"]


@dataclass
class WeeklyInputs:
    """Données de développement nécessaires à la simulation (aucune donnée de backtest)."""

    cells: CellData
    tindex: TimeIndex
    weekly: dict[str, pd.DataFrame]       # approche -> agrégation hebdomadaire par unité
    daily: dict[str, pd.DataFrame]        # approche -> agrégation journalière par unité
    weeks: pd.DataFrame                   # table calendaire des semaines ISO
    timezone: str
    development_start: dt.date
    reconstruction: dict[str, pd.DataFrame] | None = None   # tables de la reconstruction adaptative (D24)
    policy: dict[str, pd.DataFrame] | None = None           # approche -> politique d'utilisation (calculée sinon)


@dataclass
class YearResult:
    year: int
    approach: str
    annual_issue: Issue
    forecasts: pd.DataFrame               # versions hebdomadaires (toutes stratégies)
    actuals: pd.DataFrame                 # réel par (unité, semaine) et facteur de comparaison
    shape: ShapeModel
    diagnostics: dict[str, pd.DataFrame] = field(default_factory=dict)


def assert_before(dates: pd.Series | pd.DatetimeIndex, cutoff: pd.Timestamp, what: str) -> None:
    """Garde-fou : aucune date utilisée pour un ajustement n'est postérieure à la date limite."""
    d = pd.DatetimeIndex(dates)
    if len(d) and d.max() >= cutoff:
        raise LeakageError(f"{what} : données du {d.max().date()} postérieures à la date limite {cutoff.date()}")


def history_frame(policy: pd.DataFrame, weeks: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Semaines retenues pour l'apprentissage (unité, semaine, y, poids) et variables calendaires."""
    h = policy.loc[policy["train_ok"] & (policy["week_start"] >= start),
                   ["unit_id", "direction", "iso_year", "iso_week", "week_start", "week_end", "y", "weight",
                    "reconstructed"]]
    h = h.merge(weeks[["week_start"] + CALENDAR_COLUMNS], on="week_start", how="left")
    return h[np.isfinite(h["y"]) & (h["weight"] > 0)].reset_index(drop=True)


def policy_for(inputs: WeeklyInputs, approach: str, w: WeeklyForecastConfig) -> pd.DataFrame:
    """Table de politique d'une approche (fournie par l'étape ou calculée à partir des agrégations)."""
    if inputs.policy is not None and approach in inputs.policy:
        return inputs.policy[approach]
    return build_policy_tables(w, inputs.weekly, inputs.reconstruction)[approach]


def training_summary(hist: pd.DataFrame, label: str) -> pd.DataFrame:
    """Semaines d'apprentissage effectivement utilisées (effectifs, poids, part reconstruite)."""
    return pd.DataFrame([{"fit": label, "n_units": hist["unit_id"].nunique(), "n_unit_weeks": len(hist),
                          "n_reconstructed": int(hist["reconstructed"].sum()), "sum_weights": float(hist["weight"].sum()),
                          "first_week": hist["week_start"].min(), "last_week": hist["week_start"].max()}])


def year_targets(units: list[tuple[str, str]], yw: pd.DataFrame) -> pd.DataFrame:
    """Toutes les (unité, semaine) de l'année, ordre unité puis semaine (remise en forme (U, W))."""
    t = pd.concat([yw.assign(unit_id=u, direction=d) for u, d in units], ignore_index=True)
    return t


def unit_week_matrix(table: pd.DataFrame, column: str, units: list[tuple[str, str]], yw: pd.DataFrame) -> np.ndarray:
    pv = table.pivot_table(index="unit_id", columns="week_start", values=column, observed=True)
    return pv.reindex(index=[u for u, _ in units], columns=yw["week_start"]).to_numpy("float64")


def records(strategy: str, method: str, base_method: str, approach: str, units: list[tuple[str, str]],
            yw: pd.DataFrame, issue: Issue, cols: np.ndarray, values: np.ndarray, horizon: np.ndarray,
            lead: np.ndarray, n_pairs: np.ndarray | None, model_version: str,
            trained_cutoff: pd.Timestamp | None) -> pd.DataFrame:
    """Format long des prévisions d'une émission (U x cibles)."""
    n_u, n_t = values.shape
    tw = yw.iloc[cols]
    return pd.DataFrame({
        "strategy": strategy, "method": method, "base_method": base_method, "approach": approach,
        "spatial_granularity": "ring" if approach == "ring" else "segment",
        "unit_id": np.repeat([u for u, _ in units], n_t), "direction": np.repeat([d for _, d in units], n_t),
        "temporal_granularity": "week",
        "target_iso_year": np.tile(tw["iso_year"].to_numpy(), n_u),
        "target_iso_week": np.tile(tw["iso_week"].to_numpy(), n_u),
        "target_start": np.tile(tw["week_start"].to_numpy(), n_u),
        "issue_id": issue.issue_id, "issue_kind": issue.kind, "issue_sequence": issue.sequence,
        "issue_time_utc": issue.issue_utc, "issue_time_local": issue.issue_local,
        "data_cutoff_utc": issue.cutoff_utc,
        "horizon_weeks": np.tile(horizon, n_u), "lead_days": np.tile(lead, n_u),
        "value": values.ravel(),
        "n_comparison_weeks": np.repeat(n_pairs if n_pairs is not None else np.zeros(n_u, int), n_t),
        "model_version": model_version,
        "trained_cutoff_utc": trained_cutoff,
    })


# --------------------------------------------------------------------------- profils
def fit_profiles(inputs: WeeklyInputs, approach: str, w: WeeklyForecastConfig, start: pd.Timestamp,
                 cutoff: pd.Timestamp) -> tuple[dict[str, HierarchicalTable], dict[str, pd.DataFrame]]:
    """Coefficients journaliers, parts spatiales et profils horaires ajustés sur [start, cutoff)."""
    days = inputs.tindex.days
    dis = w.disaggregation
    weekly, daily = inputs.weekly[approach], inputs.daily[approach]
    wk = weekly[(weekly["week_start"] >= start) & completed_weeks_mask(weekly["week_start"], cutoff)]
    dy = daily[(daily["date"] >= start) & (daily["date"] < cutoff)]
    drows = daily_coefficient_rows(dy, wk, days, approach)
    assert_before(drows["date"], cutoff, "coefficients journaliers")
    tables = {"daily": fit_daily_coefficients(drows, dis.daily)}
    diag = {"daily_coefficient_stats": tables["daily"].stats(),
            "daily_coefficient_stability": stability_table(drows, "coef", tables["daily"].levels[0])}
    day_allowed = np.asarray((days["date"] >= start) & (days["date"] < cutoff))
    keys = sorted({k for lvl in dis.hourly.levels for k in lvl} & set(DAY_KEYS))
    hrows = hourly_coefficient_rows(inputs.cells, inputs.tindex, day_allowed, w.coverage.min_profile_day_coverage, keys)
    tables["hourly"] = fit_hourly_profiles(hrows, dis.hourly)
    diag["hourly_profile_stats"] = tables["hourly"].stats()
    diag["hourly_profile_stability"] = stability_table(hrows, "coef", ["direction", "day_type"], ["hour"])
    del hrows
    if approach == "ring":
        seg_daily, ring_daily = inputs.daily["segment"], inputs.daily["ring"]
        in_win = lambda f: f[(f["date"] >= start) & (f["date"] < cutoff)]  # noqa: E731
        srows = spatial_share_rows(in_win(seg_daily), in_win(ring_daily), days)
        assert_before(srows["date"], cutoff, "parts spatiales")
        tables["spatial"] = fit_spatial_shares(srows, dis.spatial)
        diag["spatial_share_stats"] = tables["spatial"].stats()
        diag["spatial_share_stability"] = stability_table(srows, "share", ["iu_ac"])
    return tables, diag


# --------------------------------------------------------------------------- simulation
def simulate_year(inputs: WeeklyInputs, year: int, approach: str, w: WeeklyForecastConfig,
                  bounds: tuple[float, float] | None) -> YearResult:
    """Prévision initiale, corrections hebdomadaires et prévisions glissantes d'une année cible."""
    tz = inputs.timezone
    start = pd.Timestamp(w.history_start or inputs.development_start)
    ai = annual_issue(year, w.issuance, tz)
    yw = weeks_of_iso_year(inputs.weeks, year)
    n_w = len(yw)

    # 1. Désagrégation figée pour l'année (données antérieures à la prévision initiale).
    tables, diag = fit_profiles(inputs, approach, w, start, ai.cutoff_date)
    rows = year_rows(inputs.tindex, year)
    shape = build_shape(approach, inputs.cells, inputs.tindex, rows, tables["daily"], tables["hourly"],
                        tables.get("spatial"))
    units = shape.units
    n_u = len(units)
    diag["levels_used"] = pd.concat(
        [pd.Series(v.ravel()).value_counts().rename_axis("level").reset_index(name="n").assign(table=k)
         for k, v in shape.levels_used.items()], ignore_index=True)

    # 2. Réel de l'année (observations seules) et facteur de comparaison sur les cellules valides.
    weekly = inputs.weekly[approach]
    wy = weekly[weekly["iso_year"] == year]
    actual = unit_week_matrix(wy, "k_mean_observed", units, yw)
    coverage = unit_week_matrix(wy, "temporal_coverage", units, yw)
    factor = shape.matched_factor(np.isfinite(inputs.cells.k_obs[rows]))
    pair_ok = (coverage >= w.coverage.min_pair_coverage) & np.isfinite(actual) & np.isfinite(factor)
    policy = policy_for(inputs, approach, w)
    py = policy[policy["iso_year"] == year]
    train_ok_m = unit_week_matrix(py.assign(v=py["train_ok"].astype(float)), "v", units, yw) == 1
    corr_ok_m = unit_week_matrix(py.assign(v=py["corr_ok"].astype(float)), "v", units, yw) == 1
    y_m = unit_week_matrix(py, "y", units, yw)
    weight_m = unit_week_matrix(py, "weight", units, yw)
    if w.usage.corrections == "observed_matched":       # cellules observées appariées (vérité réelle)
        act_c, fac_c, pair_c, wt_c = actual, factor, corr_ok_m & np.isfinite(actual) & np.isfinite(factor), None
    else:                                               # niveau reconstruit de la semaine, pondéré
        act_c, fac_c = y_m, np.ones_like(factor)
        pair_c, wt_c = corr_ok_m & np.isfinite(y_m), np.nan_to_num(weight_m)
    act = pd.DataFrame({"approach": approach, "unit_id": np.repeat([u for u, _ in units], n_w),
                        "direction": np.repeat([d for _, d in units], n_w),
                        "target_start": np.tile(yw["week_start"].to_numpy(), n_u),
                        "target_iso_year": year, "target_iso_week": np.tile(yw["iso_week"].to_numpy(), n_u),
                        "vacation_week_category": np.tile(yw["vacation_week_category"].astype(str).to_numpy(), n_u),
                        "actual": actual.ravel(), "matched_factor": factor.ravel(),
                        "temporal_coverage": coverage.ravel(), "pair_ok": pair_ok.ravel(),
                        "train_ok": train_ok_m.ravel(), "corr_ok": pair_c.ravel(), "weight": weight_m.ravel()})

    history = history_frame(policy, inputs.weeks, start)
    targets_all = year_targets(units, yw)
    out: list[pd.DataFrame] = []

    # 3. Stratégie A : prévision initiale figée.
    hist_a = history[completed_weeks_mask(history["week_start"], ai.cutoff_date)]
    assert_before(hist_a["week_end"], ai.cutoff_date, f"prévision initiale {year}")
    diag["training_set"] = training_summary(hist_a, f"A:{ai.issue_id}")
    ta = target_weeks(ai, yw, None)
    if len(ta) != n_w:
        raise LeakageError(f"Prévision initiale {year} : des semaines de l'année sont déjà observées")
    a_levels: dict[str, np.ndarray] = {}
    all_cols = np.arange(n_w)
    for spec in w.annual.methods:
        model = make_model(spec.name, spec.kind, spec.params, w.min_history_weeks).fit(hist_a)
        a_levels[spec.name] = model.predict(targets_all).reshape(n_u, n_w)
        out.append(records("A", spec.name, "", approach, units, yw, ai, all_cols, a_levels[spec.name],
                           ta["horizon_weeks"].to_numpy(), ta["lead_days"].to_numpy(), None, model.version,
                           ai.cutoff_utc))

    # 4. Émissions hebdomadaires : B (corrections de A) et C (prévisions indépendantes).
    base = a_levels[w.correction.base_method]
    base_matched = base * fac_c
    training = [diag["training_set"]]
    corrections = expand_variants(w.correction.variants)
    forecasters = [RollingForecaster(m, next(s for s in w.annual.methods if s.name == m.base_method),
                                     w.rolling.retrain_every_weeks, w.min_history_weeks) for m in w.rolling.methods]
    for issue in weekly_issues(year, yw, w.issuance, tz):
        done = completed_weeks_mask(yw["week_start"], issue.cutoff_date)
        n_done = int(done.sum())
        if n_done and not done[:n_done].all():
            raise LeakageError("Semaines complètes non contiguës")
        tw = target_weeks(issue, yw, w.issuance.revision_horizon_weeks)
        if tw.empty:
            continue
        cols = np.flatnonzero(yw["week_start"].isin(tw["week_start"]).to_numpy())
        horizon, lead = tw["horizon_weeks"].to_numpy(), tw["lead_days"].to_numpy()
        for spec in corrections:
            vals, n_pairs = correct(base, act_c, base_matched, fac_c, pair_c, n_done, cols, horizon, spec, wt_c)
            out.append(records("B", spec.name, w.correction.base_method, approach, units, yw, issue, cols, vals,
                               horizon, lead, n_pairs, f"correction:{spec.name}", None))
        for fc in forecasters:
            if fc.needs_retrain(issue.sequence):
                hist_c = history[completed_weeks_mask(history["week_start"], issue.cutoff_date)]
                assert_before(hist_c["week_end"], issue.cutoff_date, f"stratégie C {year}")
                fc.retrain(hist_c, targets_all, issue.cutoff_utc)
                training.append(training_summary(hist_c, f"C:{fc.spec.name}:{issue.issue_id}"))
            vals, n_pairs = fc.forecast((n_u, n_w), act_c, fac_c, pair_c, n_done, cols, horizon, wt_c)
            out.append(records("C", fc.spec.name, "", approach, units, yw, issue, cols, vals, horizon, lead,
                               n_pairs, fc.version, fc.trained_cutoff))
    forecasts = pd.concat(out, ignore_index=True)
    for c in ("strategy", "method", "base_method", "approach", "spatial_granularity", "unit_id", "direction",
              "temporal_granularity", "issue_id", "issue_kind", "model_version"):
        forecasts[c] = forecasts[c].astype("category")
    diag["training_set"] = pd.concat(training, ignore_index=True)
    diag["coherence_reference"] = shape.coherence(a_levels[w.annual.reference_method], bounds)
    # Réel apparié et facteur d'appariement (D22) : enregistrés pour l'analyse a posteriori (D29), qui n'a alors
    # plus besoin de reconstruire les facteurs de forme pour comparer prévisions et réel.
    diag["actuals"] = act[[c for c in ("unit_id", "direction", "target_start", "actual", "matched_factor",
                                       "pair_ok", "vacation_week_category") if c in act.columns]]
    log.info("Année %d, approche %s : %s prévisions hebdomadaires (%d unités, %d semaines)",
             year, approach, f"{len(forecasts):,}", n_u, n_w)
    return YearResult(year, approach, ai, forecasts, act, shape, diag)
