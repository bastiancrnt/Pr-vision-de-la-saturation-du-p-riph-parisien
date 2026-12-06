"""Évaluation des stratégies hebdomadaires A, B, C (D22).

Principes :
- vérité terrain = observations réelles uniquement (jamais de valeur reconstruite) ;
- comparaison hebdomadaire « appariée » : prévision comparable = niveau x facteur de forme moyen sur les
  cellules valides de la semaine (mêmes tronçons, mêmes heures que le réel) ; semaines retenues si leur
  couverture atteint `min_pair_coverage` ;
- périmètre commun : à un horizon donné, B et C sont comparés sur les mêmes (unité, semaine) ; le gain
  relatif est calculé face à la prévision initiale de référence sur ces mêmes lignes ;
- mailles journalière et horaire : une même matrice de cellules communes pour toutes les prévisions
  comparées (toutes approches spatiales confondues) ;
- décomposition : `oracle/weekly_actual` (niveau hebdomadaire réel désagrégé) mesure l'erreur due aux seuls
  coefficients journaliers, parts spatiales et profils horaires ; `oracle/daily_actual` (niveau journalier
  réel désagrégé) celle des seuls profils horaires. L'écart entre une stratégie et l'oracle hebdomadaire
  est imputable à la prévision hebdomadaire.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.config import EvaluationConfig
from periph.disaggregation.reconciliation import clip_preserving_mean
from periph.evaluation.metrics import congestion_class
from periph.weekly.simulation import YearResult

STRATEGY_KEYS = ["approach", "strategy", "method"]


# --------------------------------------------------------------------------- outils
def _agg(frame: pd.DataFrame, by: list[str], with_reference: bool) -> pd.DataFrame:
    f = frame.assign(abs_err=frame["err"].abs(), sq_err=frame["err"] ** 2)
    cols = {"n": ("err", "size"), "mae": ("abs_err", "mean"), "rmse": ("sq_err", "mean"), "bias": ("err", "mean")}
    if with_reference:
        f = f.assign(abs_ref=f["err_ref"].abs(), sq_ref=f["err_ref"] ** 2)
        cols.update({"mae_reference": ("abs_ref", "mean"), "rmse_reference": ("sq_ref", "mean"),
                     "bias_reference": ("err_ref", "mean")})
    out = f.groupby(by, observed=True, dropna=False).agg(**cols).reset_index()
    out["rmse"] = np.sqrt(out["rmse"])
    if with_reference:
        out["rmse_reference"] = np.sqrt(out["rmse_reference"])
        out["skill_mae"] = 1 - out["mae"] / out["mae_reference"]
    return out


def _with_all_years(frame: pd.DataFrame, by: list[str], with_reference: bool) -> pd.DataFrame:
    per_year = _agg(frame, ["target_iso_year"] + by, with_reference)
    pooled = _agg(frame, by, with_reference).assign(target_iso_year="all")
    return pd.concat([per_year.astype({"target_iso_year": str}), pooled], ignore_index=True)


# --------------------------------------------------------------------------- maille hebdomadaire
def matched_frame(forecasts: pd.DataFrame, actuals: pd.DataFrame, reference_method: str,
                  eval_cfg: EvaluationConfig) -> pd.DataFrame:
    """Prévisions jointes au réel apparié et à la prévision initiale de référence (semaines comparables)."""
    cols = ["approach", "unit_id", "target_start", "actual", "matched_factor", "pair_ok", "vacation_week_category"]
    keep = ["strategy", "method", "approach", "unit_id", "direction", "target_iso_year", "target_start",
            "horizon_weeks", "issue_sequence", "value"]
    act = actuals[cols].astype({"approach": str, "unit_id": str})
    f = forecasts[keep].astype({"approach": str, "unit_id": str}).merge(act, on=["approach", "unit_id", "target_start"],
                                                                         how="inner")
    f = f[f["pair_ok"] & np.isfinite(f["value"])].copy()
    f["pred"] = f["value"] * f["matched_factor"]
    f["err"] = f["pred"] - f["actual"]
    ref = f.loc[(f["strategy"] == "A") & (f["method"] == reference_method),
                ["approach", "unit_id", "target_start", "pred"]].rename(columns={"pred": "pred_reference"})
    f = f.merge(ref, on=["approach", "unit_id", "target_start"], how="left")
    f["err_ref"] = f["pred_reference"] - f["actual"]
    f["congestion_class"] = congestion_class(f["actual"].to_numpy(), eval_cfg.congestion_bins,
                                             eval_cfg.congestion_labels).astype(str)
    # Périmètre commun B/C : (approche, horizon, unité, semaine) présents pour toutes les méthodes B et C.
    bc = f["strategy"].isin(["B", "C"]) & np.isfinite(f["err_ref"])
    n_methods = f[bc].groupby("approach")[["strategy", "method"]].apply(lambda g: len(g.drop_duplicates()))
    key = ["approach", "horizon_weeks", "unit_id", "target_start"]
    count = f[bc].groupby(key, observed=True)["method"].transform("size")
    f["in_common_set"] = False
    f.loc[count.index, "in_common_set"] = (count == f.loc[count.index, "approach"].map(n_methods)).to_numpy()
    f.loc[f["strategy"] == "A", "in_common_set"] = np.isfinite(f.loc[f["strategy"] == "A", "err_ref"])
    return f


def weekly_tables(matched: pd.DataFrame, cell_horizons: list[int]) -> dict[str, pd.DataFrame]:
    """Tables de métriques hebdomadaires (par année et toutes années confondues)."""
    m = matched[matched["in_common_set"]]
    bc = m[m["strategy"].isin(["B", "C"])]
    a = m[m["strategy"] == "A"]
    sel = pd.concat([a, bc[bc["horizon_weeks"].isin(cell_horizons)]])
    sel = sel.assign(horizon_group=np.where(sel["strategy"] == "A", "annual", sel["horizon_weeks"].astype(str)))
    tables = {
        "weekly_overall": _with_all_years(pd.concat([a, bc]), STRATEGY_KEYS, True),
        "weekly_by_horizon": _with_all_years(m, STRATEGY_KEYS + ["horizon_weeks"], True),
        "weekly_by_direction": _with_all_years(sel, STRATEGY_KEYS + ["horizon_group", "direction"], True),
        "weekly_by_category": _with_all_years(sel, STRATEGY_KEYS + ["horizon_group", "vacation_week_category"], True),
        "weekly_by_congestion": _with_all_years(sel, STRATEGY_KEYS + ["horizon_group", "congestion_class"], True),
    }
    return tables


def revision_tables(matched: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Révisions successives d'une même cible : amplitude, stabilité, amélioration ou dégradation."""
    f = matched[matched["strategy"].isin(["B", "C"])].sort_values("issue_sequence")
    series = STRATEGY_KEYS + ["unit_id", "target_start"]
    g = f.groupby(series, observed=True)
    f = f.assign(revision=g["pred"].diff(), prev_abs_err=g["err"].shift().abs(), abs_err=f["err"].abs())
    rev = f[f["revision"].notna()].copy()
    rev["improved"] = rev["abs_err"] < rev["prev_abs_err"] - 1e-12
    rev["degraded"] = rev["abs_err"] > rev["prev_abs_err"] + 1e-12
    rev["abs_err_change"] = rev["abs_err"] - rev["prev_abs_err"]
    by = ["target_iso_year"] + STRATEGY_KEYS + ["horizon_weeks"]
    revisions = rev.assign(abs_revision=rev["revision"].abs()).groupby(by, observed=True).agg(
        n=("revision", "size"), mean_abs_revision=("abs_revision", "mean"),
        share_improved=("improved", "mean"), share_degraded=("degraded", "mean"),
        mean_abs_err_change=("abs_err_change", "mean")).reset_index()
    stab = g.agg(n_versions=("pred", "size"), std_versions=("pred", "std"),
                 range_versions=("pred", lambda s: s.max() - s.min()),
                 first_abs_err=("err", lambda s: abs(s.iloc[0])), last_abs_err=("err", lambda s: abs(s.iloc[-1])))
    stability = stab.reset_index().merge(f[series + ["target_iso_year"]].drop_duplicates(), on=series)
    stability = stability.groupby(["target_iso_year"] + STRATEGY_KEYS, observed=True).agg(
        n_targets=("n_versions", "size"), mean_versions=("n_versions", "mean"),
        mean_std_versions=("std_versions", "mean"), mean_range_versions=("range_versions", "mean"),
        mae_first_version=("first_abs_err", "mean"), mae_last_version=("last_abs_err", "mean")).reset_index()
    return {"revisions_by_horizon": revisions, "revision_stability": stability}


# --------------------------------------------------------------------------- mailles journalière et horaire
def _grouped(codes: np.ndarray, labels: list[str], err: np.ndarray) -> pd.DataFrame:
    k = len(labels)
    n = np.bincount(codes, minlength=k).astype("float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        mae = np.bincount(codes, np.abs(err), k) / n
        rmse = np.sqrt(np.bincount(codes, err ** 2, k) / n)
        bias = np.bincount(codes, err, k) / n
    return pd.DataFrame({"group": labels, "n": n.astype(np.int64), "mae": mae, "rmse": rmse, "bias": bias})


def _breakdowns(err: np.ndarray, actual: np.ndarray, rows: np.ndarray, cols: np.ndarray, directions: np.ndarray,
                week_category: np.ndarray, eval_cfg: EvaluationConfig) -> pd.DataFrame:
    """Métriques globales, par sens, catégorie de vacances et classe de congestion."""
    frames = [_grouped(np.zeros(len(err), int), ["all"], err).assign(breakdown="overall")]
    for name, values in (("direction", directions[cols]), ("vacation_week_category", week_category[rows])):
        labels, codes = np.unique(values.astype(str), return_inverse=True)
        frames.append(_grouped(codes, list(labels), err).assign(breakdown=name))
    cc = congestion_class(actual, eval_cfg.congestion_bins, eval_cfg.congestion_labels)
    codes = np.asarray(cc.codes)
    ok = codes >= 0
    frames.append(_grouped(codes[ok], list(cc.categories), err[ok]).assign(breakdown="congestion_class"))
    out = pd.concat(frames, ignore_index=True)
    return out[out["n"] > 0]


def level_matrices(res: YearResult, horizon: int | None) -> dict[tuple[str, str], np.ndarray]:
    """Niveaux (U, W) à évaluer : A (version unique), B et C émis à `horizon`, oracle hebdomadaire."""
    sh = res.shape
    units = [u for u, _ in sh.units]
    weeks = pd.DatetimeIndex(res.actuals.drop_duplicates("target_start")["target_start"])
    f = res.forecasts
    sel = f["strategy"] == "A" if horizon is None else (f["strategy"] == "A") | (f["horizon_weeks"] == horizon)
    out = {}
    for (strategy, method), g in f[sel].groupby(["strategy", "method"], sort=False):
        pv = g.pivot_table(index="unit_id", columns="target_start", values="value")
        out[(strategy, method)] = pv.reindex(index=units, columns=weeks).to_numpy("float64")
    act = res.actuals
    actual = act["actual"].to_numpy().reshape(len(units), len(weeks))
    factor = act["matched_factor"].to_numpy().reshape(len(units), len(weeks))
    with np.errstate(invalid="ignore", divide="ignore"):
        out[("oracle", "weekly_actual")] = np.where(act["pair_ok"].to_numpy().reshape(actual.shape),
                                                    actual / factor, np.nan)
    return out


def daily_oracle_cells(res: YearResult, k_obs: np.ndarray) -> np.ndarray:
    """Cellules obtenues en désagrégeant le niveau journalier réel avec les seuls profils horaires."""
    sh = res.shape
    valid = np.isfinite(k_obs)
    s = np.add.reduceat(np.where(valid, k_obs, 0.0), sh.day_starts, axis=0)
    n = np.add.reduceat(valid.astype("float64"), sh.day_starts, axis=0)
    c = np.add.reduceat(np.where(valid, sh.hourly, 0.0), sh.day_starts, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        level = np.where(n > 0, s / c, np.nan)        # moyenne réelle / moyenne des coefficients (mêmes heures)
    return level[sh.day_of_row] * sh.hourly


def cell_tables(results: list[YearResult], k_obs: np.ndarray, horizons: list[int], eval_cfg: EvaluationConfig,
                bounds: tuple[float, float] | None, min_day_coverage: float) -> pd.DataFrame:
    """Métriques horaires et journalières par tronçon d'une année, sur des cellules communes."""
    if not results:
        return pd.DataFrame()
    sh0 = results[0].shape
    week_category = results[0].actuals.drop_duplicates("target_start")["vacation_week_category"].to_numpy()
    week_cat_rows = week_category[sh0.week_of_row]
    frames = []
    for horizon in [None] + list(horizons):
        mats = {(r.approach,) + k: (r, v) for r in results for k, v in level_matrices(r, horizon).items()}
        common = np.isfinite(k_obs)
        for (_, _, _), (r, lv) in mats.items():
            common &= np.isfinite(lv[r.shape.unit_of_segment][:, r.shape.week_of_row].T * r.shape.cell_shape)
        group = "annual" if horizon is None else str(horizon)
        cells_list = [((r.approach, "oracle", "daily_actual"), r, None) for r in results]
        cells_list += [(key, r, lv) for key, (r, lv) in mats.items()]
        for (approach, strategy, method), r, lv in cells_list:
            if lv is None:
                cells = daily_oracle_cells(r, k_obs)
                if bounds is not None:
                    cells, _ = clip_preserving_mean(cells, r.shape.day_starts, *bounds)
            else:
                cells, _ = r.shape.cells(lv, bounds)
            rr, cc = np.nonzero(common)
            err = cells[rr, cc] - k_obs[rr, cc]
            hourly = _breakdowns(err, k_obs[rr, cc], rr, cc, r.shape.directions, week_cat_rows, eval_cfg)
            # Journalier : moyennes sur les mêmes heures communes, jours suffisamment couverts.
            ds = r.shape.day_starts
            n = np.add.reduceat(common.astype("float64"), ds, axis=0)
            f_d = np.add.reduceat(np.where(common, cells, 0.0), ds, axis=0)
            a_d = np.add.reduceat(np.where(common, k_obs, 0.0), ds, axis=0)
            ok = n >= min_day_coverage * r.shape.n_hours[:, None]
            dr, dc = np.nonzero(ok)
            derr = (f_d[dr, dc] - a_d[dr, dc]) / n[dr, dc]
            day_week = r.shape.week_of_day
            daily = _breakdowns(derr, a_d[dr, dc] / n[dr, dc], day_week[dr], dc, r.shape.directions, week_category,
                                eval_cfg)
            for gran, t in (("hour", hourly), ("day", daily)):
                frames.append(t.assign(target_iso_year=r.year, approach=approach, strategy=strategy, method=method,
                                       horizon_group=group, granularity=gran))
    out = pd.concat(frames, ignore_index=True)
    first = ["target_iso_year", "horizon_group", "granularity", "approach", "strategy", "method", "breakdown", "group"]
    return out[first + [c for c in out.columns if c not in first]]
