"""Campagne de masquage : applique toutes les méthodes aux mêmes masques et mesure les erreurs.

Pour chaque lot (un scénario) :
1. copie masquée de k ; paramètres horaires et coefficients journaliers RÉAJUSTÉS sur la période
   d'ajustement de cette copie (les valeurs masquées n'y entrent jamais) ;
2. cadre `historical` pour tous les cas ; cadre `realtime` en plus pour les cas hors échantillon (2024-2025),
   seuls cas pour lesquels des paramètres ajustés sur 2020-2023 sont strictement antérieurs ;
3. méthodes horaires (toutes les cellules masquées) puis méthodes journalières (journées traitées à la
   maille journalière ; heures masquées des autres journées complétées par la méthode horaire de repli) ;
4. moyennes hebdomadaires reconstruites comparées à la vérité avant masquage, sur le même ensemble de
   cellules. Une cellule non reconstruite (méthode en échec) est exclue du numérateur et du dénominateur
   (repli sur M0 pour cette cellule) : toutes les méthodes sont évaluées sur TOUS les cas, le taux de
   réussite est publié à côté de l'erreur.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from periph.recovery.config import RecoveryConfig
from periph.recovery.daily_methods import BehaviourSpec, DailyContext
from periph.recovery.data import RecoveryData
from periph.recovery.descriptors import ring_week_features, segment_week_features
from periph.recovery.hourly_methods import HourlyContext, NeighbourPool, calendar_keys
from periph.recovery.masks import Batch

log = logging.getLogger(__name__)

SEG_FEATURES = ["coverage", "n_missing_h", "n_gaps", "max_gap_h", "n_full_missing_days",
                "max_consecutive_full_days", "n_partial_days", "spatial_availability", "ring_simultaneous_share",
                "missing_peak_share", "missing_weekend_share"]
RING_FEATURES = ["cell_coverage", "temporal_coverage", "share_segments_week_ok", "max_simultaneous_missing_share",
                 "hours_missing_ge20pct", "hours_missing_ge50pct", "hours_missing_ge90pct"]


@dataclass
class StagePlan:
    """Méthodes d'une étape de la campagne."""

    name: str
    behaviour_specs: list[BehaviourSpec]
    partial_day_method: str
    hybrid_spatial_method: str | None
    hourly_methods: list[str] | None = None        # None : toutes


@dataclass
class StageResult:
    weekly: list[pd.DataFrame] = field(default_factory=list)
    daily: list[pd.DataFrame] = field(default_factory=list)
    hourly: list[pd.DataFrame] = field(default_factory=list)
    timings: list[pd.DataFrame] = field(default_factory=list)
    cases: list[pd.DataFrame] = field(default_factory=list)

    def frames(self) -> dict[str, pd.DataFrame]:
        cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()   # noqa: E731
        return {"weekly": cat(self.weekly), "daily": cat(self.daily), "hourly": cat(self.hourly),
                "timings": cat(self.timings), "cases": cat(self.cases)}


class Campaign:
    def __init__(self, data: RecoveryData, cfg: RecoveryConfig) -> None:
        self.d, self.cfg = data, cfg
        self.pool = NeighbourPool.build(data, cfg.topcorr_radius)
        self.cal_keys = calendar_keys(data)
        kt = data.k_t
        fin = np.isfinite(kt)
        w_start, _ = data.week_bounds
        d_start, _ = data.day_bounds
        self.week_n0 = np.add.reduceat(fin.astype(np.int64), w_start, axis=0)
        self.week_s0 = np.add.reduceat(np.where(fin, kt, 0.0), w_start, axis=0)
        self.day_n0 = np.add.reduceat(fin.astype(np.int64), d_start, axis=0)
        self.day_s0 = np.add.reduceat(np.where(fin, kt, 0.0), d_start, axis=0)

    # ================================================================== lot
    def run_batch(self, batch: Batch, plan: StagePlan, result: StageResult) -> None:
        d, cfg = self.d, self.cfg
        if batch.cases.empty:
            return
        t0 = time.perf_counter()
        km = d.k_all.copy()
        km[batch.rows, batch.cols_all] = np.nan
        hctx = HourlyContext(d, cfg, km, self.pool, self.cal_keys)
        dctx = DailyContext(d, cfg, km)
        fit_seconds = time.perf_counter() - t0

        tsel = d.all_to_t[batch.cols_all] >= 0
        rows = batch.rows[tsel]
        cols = d.all_to_t[batch.cols_all[tsel]]
        case = batch.case_of_cell[tsel]
        truth = d.k_t[rows, cols]
        cases = batch.cases
        weeks = cases["week_index"].to_numpy()

        seg_feat = segment_week_features(km, d, cfg.reference_depth, cfg.peak_hours).set_index(["week_index", "col_t"])
        cov = d.settings.weekly_forecast.coverage
        ring_feat = ring_week_features(km, d, cov.min_spatial_coverage, cov.min_week_coverage).set_index(
            ["week_index", "direction"])

        periods = cases["period"].to_numpy()
        timings = [{"stage": plan.name, "scenario": batch.scenario.name, "method": "_fit_parameters",
                    "framework": "all", "seconds": fit_seconds, "n_items": len(rows)}]
        for fw in ("historical", "realtime"):
            cmask = np.ones(len(cases), bool) if fw == "historical" else periods == "oos"
            if not cmask.any():
                continue
            sel = cmask[case]
            self._run_framework(batch, plan, fw, hctx, dctx, rows[sel], cols[sel], case[sel], truth[sel], weeks,
                                seg_feat, ring_feat, cmask, result, timings)
        result.timings.append(pd.DataFrame(timings))
        result.cases.append(cases.assign(stage=plan.name, n_cells_masked_target=np.bincount(case, minlength=len(cases))))
        log.info("[%s] %s : %d cas, %d cellules masquées, %.1f s", plan.name, batch.scenario.name, len(cases),
                 len(rows), time.perf_counter() - t0)

    # ================================================================== un cadre
    def _run_framework(self, batch, plan, fw, hctx, dctx, rows, cols, case, truth, weeks, seg_feat, ring_feat,
                       cmask, result, timings) -> None:
        d, cfg = self.d, self.cfg
        _, w_end = d.week_bounds
        limit = None
        if fw == "realtime":
            limit = w_end[weeks[case]] + 24 * cfg.realtime_extra_days

        # ---- méthodes horaires
        t0 = time.perf_counter()
        hest = hctx.estimate_all(rows, cols, limit)
        if plan.hourly_methods is not None:
            keep = set(plan.hourly_methods) | {plan.partial_day_method} | (
                {plan.hybrid_spatial_method} if plan.hybrid_spatial_method else set())
            hest = {k: v for k, v in hest.items() if k in keep}
        for name, sec in hctx.timings.items():
            if name in hest:
                timings.append({"stage": plan.name, "scenario": batch.scenario.name, "method": name,
                                "framework": fw, "seconds": sec, "n_items": len(rows)})

        # ---- unités (cas, tronçon) et tâches journalières (cas, jour, tronçon)
        day = d.day_of_row[rows]
        unit_keys, unit = np.unique(np.column_stack([case, cols]), axis=0, return_inverse=True)
        unit = unit.ravel()
        task_keys, task = np.unique(np.column_stack([case, day, cols]), axis=0, return_inverse=True)
        task = task.ravel()
        n_u, n_k = len(unit_keys), len(task_keys)
        t_case, t_day, t_col = task_keys[:, 0], task_keys[:, 1], task_keys[:, 2]
        t_unit = np.searchsorted(unit_keys[:, 0] * 10_000 + unit_keys[:, 1], t_case * 10_000 + t_col)
        u_case, u_col = unit_keys[:, 0], unit_keys[:, 1]
        u_week = weeks[u_case]
        S0w = self.week_s0[u_week, u_col]
        N0w = self.week_n0[u_week, u_col].astype(float)
        S0d = self.day_s0[t_day, t_col]
        N0d = self.day_n0[t_day, t_col].astype(float)
        bc = lambda idx, w, n: np.bincount(idx, weights=w, minlength=n)            # noqa: E731
        St_u, Nm_u = bc(unit, truth, n_u), bc(unit, None, n_u)
        St_d, Nm_d = bc(task, truth, n_k), bc(task, None, n_k)
        n_hours_day = d.days["n_hours"].to_numpy()[t_day]
        dl_task = dctx.day_n[t_day, t_col] < cfg.day_level_max_coverage * n_hours_day
        dl_cell = dl_task[task]

        num_u: dict[str, np.ndarray] = {}
        den_u: dict[str, np.ndarray] = {}
        succ_u: dict[str, np.ndarray] = {}
        day_est: dict[str, tuple[np.ndarray, str]] = {}
        hourly_rows = []
        ctx_peak = np.isin(d.hour[rows], cfg.peak_hours)
        ctx_we = d.dow[rows] >= 5
        period_cell = batch.cases["period"].to_numpy()[case]

        num_u["M0_aucune"] = S0w - St_u
        den_u["M0_aucune"] = N0w - Nm_u
        succ_u["M0_aucune"] = np.zeros(n_u)
        for name, est in hest.items():
            ok = np.isfinite(est)
            e0 = np.where(ok, est, 0.0)
            num_u[name] = S0w - St_u + bc(unit, e0, n_u)
            den_u[name] = N0w - Nm_u + bc(unit, ok.astype(float), n_u)
            succ_u[name] = bc(unit, ok.astype(float), n_u) / Nm_u
            Se_d, Ns_d = bc(task, e0, n_k), bc(task, ok.astype(float), n_k)
            with np.errstate(invalid="ignore", divide="ignore"):
                day_est[name] = ((S0d - St_d + Se_d) / (N0d - Nm_d + Ns_d), "hourly_then_mean")
            hourly_rows.append(_hourly_agg(name, "hourly", est, truth, period_cell, ctx_peak, ctx_we))

        # ---- méthodes journalières (journées à la maille journalière)
        filler = hest[plan.partial_day_method]
        spatial_daily = None
        if plan.hybrid_spatial_method and plan.hybrid_spatial_method in day_est:
            spatial_daily = day_est[plan.hybrid_spatial_method][0][dl_task]
        dl_idx = np.flatnonzero(dl_task)
        t1 = time.perf_counter()
        dest, ddiag = dctx.estimate(t_day[dl_idx], t_col[dl_idx], fw, plan.behaviour_specs, spatial_daily)
        timings.append({"stage": plan.name, "scenario": batch.scenario.name, "method": "_daily_methods_total",
                        "framework": fw, "seconds": time.perf_counter() - t1, "n_items": len(dl_idx)})
        f_ok = np.isfinite(filler) & ~dl_cell
        f_e0 = np.where(f_ok, filler, 0.0)
        base_num = S0w - St_u + bc(unit, f_e0, n_u)
        base_den = N0w - Nm_u + bc(unit, f_ok.astype(float), n_u)
        base_succ = bc(unit, f_ok.astype(float), n_u)
        shape = self._day_shape(hctx, t_day[dl_idx], t_col[dl_idx]) if len(dl_idx) else np.array([])
        cell_dl_pos = np.full(n_k, -1)
        cell_dl_pos[dl_idx] = np.arange(len(dl_idx))
        knn_unit: dict[str, dict[str, np.ndarray]] = {}
        for name, est in dest.items():
            full = np.full(n_k, np.nan)
            full[dl_idx] = est
            ok = np.isfinite(full)
            add_num = np.where(ok, full * N0d - (S0d - St_d), 0.0)
            add_den = np.where(ok, Nm_d, 0.0)
            num_u[name] = base_num + bc(t_unit, add_num, n_u)
            den_u[name] = base_den + bc(t_unit, add_den, n_u)
            succ_u[name] = (base_succ + bc(t_unit, add_den, n_u)) / Nm_u
            day_est[name] = (full, "daily_direct")
            # heures : désagrégation par la forme du profil calendaire (DL), méthode de repli ailleurs
            pos = cell_dl_pos[task]
            h = np.where(dl_cell, np.nan, filler)
            in_dl = dl_cell & (pos >= 0)
            if len(dl_idx):
                h[in_dl] = full[task[in_dl]] * shape_cell(hctx, rows[in_dl], cols[in_dl], shape, pos[in_dl])
            hourly_rows.append(_hourly_agg(name, "daily_shape_disaggregated", h, truth, period_cell, ctx_peak, ctx_we))
            for x in ("best_distance", "dispersion"):
                key = f"{name}__{x}"
                if key in ddiag:
                    v = np.full(n_k, np.nan)
                    v[dl_idx] = ddiag[key]
                    fin = np.isfinite(v)
                    s = bc(t_unit, np.where(fin, v, 0.0), n_u)
                    c = bc(t_unit, fin.astype(float), n_u)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        knn_unit.setdefault(name, {})[x] = np.where(c > 0, s / c, np.nan)
        # niveau hebdomadaire direct (coefficients calendaires), sans passer par les jours
        lev = dctx.weekly_level_calcoef(u_week, u_col)
        num_u["W_calcoef_direct"] = np.where(np.isfinite(lev), lev * N0w, S0w - St_u)
        den_u["W_calcoef_direct"] = np.where(np.isfinite(lev), N0w, N0w - Nm_u)
        succ_u["W_calcoef_direct"] = np.isfinite(lev).astype(float)

        hourly = pd.concat(hourly_rows, ignore_index=True)
        result.hourly.append(hourly.assign(stage=plan.name, scenario=batch.scenario.name, family=batch.scenario.family,
                                           framework=fw))

        # ---- tables hebdomadaires (tronçon, cercle) et journalières
        result.weekly.append(self._weekly_rows(batch, plan, fw, unit_keys, u_week, S0w, N0w, Nm_u, num_u, den_u,
                                               succ_u, knn_unit, seg_feat, ring_feat, cmask))
        result.daily.append(self._daily_rows(batch, plan, fw, task_keys, S0d, N0d, Nm_d, dl_task, day_est))

    # ================================================================== utilitaires
    def _day_shape(self, hctx: HourlyContext, days: np.ndarray, cols_t: np.ndarray):
        """Moyenne du profil calendaire sur toutes les heures de chaque jour (normalisation de la forme)."""
        start, end = self.d.day_bounds
        lens = end[days] - start[days]
        pid = np.repeat(np.arange(len(days)), lens)
        offs = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
        rr = start[days][pid] + offs
        pc = hctx.prof_cal(rr, cols_t[pid])
        ok = np.isfinite(pc)
        s = np.bincount(pid, weights=np.where(ok, pc, 0.0), minlength=len(days))
        n = np.bincount(pid, weights=ok.astype(float), minlength=len(days))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, s / n, np.nan)

    def _weekly_rows(self, batch, plan, fw, unit_keys, u_week, S0w, N0w, Nm_u, num_u, den_u, succ_u, knn_unit,
                     seg_feat, ring_feat, cmask) -> pd.DataFrame:
        d = self.d
        cases = batch.cases
        u_case, u_col = unit_keys[:, 0], unit_keys[:, 1]
        frames = []
        # tronçons évalués
        tgt = batch.seg_targets[cmask[batch.seg_targets["case_idx"].to_numpy()]]
        pos = pd.Series(np.arange(len(u_case)), index=pd.MultiIndex.from_arrays([u_case, u_col]))
        sel = pos.reindex(pd.MultiIndex.from_arrays([tgt["case_idx"], tgt["col_t"]])).dropna().astype(int).to_numpy()
        if len(sel):
            truth = S0w[sel] / N0w[sel]
            with np.errstate(invalid="ignore", divide="ignore"):   # tronçon-semaine entièrement masqué : M0 = NaN
                m0 = num_u["M0_aucune"][sel] / den_u["M0_aucune"][sel]
            feats = seg_feat.loc[list(zip(u_week[sel], u_col[sel])), SEG_FEATURES].reset_index(drop=True)
            base = pd.DataFrame({"case_idx": u_case[sel], "level": "segment", "unit": d.t_segments[u_col[sel]].astype(str),
                                 "direction": d.t_direction[u_col[sel]], "truth": truth, "m0_estimate": m0,
                                 "n_masked_cells": Nm_u[sel]})
            base = pd.concat([base, feats], axis=1)
            frames += [self._method_frame(base, name, num_u[name][sel], den_u[name][sel], succ_u[name][sel],
                                          knn_unit.get(name, {}), sel) for name in num_u]
        # cercles évalués (somme sur les tronçons du cercle ; non masqués : vérité inchangée)
        rt = batch.ring_targets[cmask[batch.ring_targets["case_idx"].to_numpy()]]
        if len(rt):
            rows = []
            for ci, dd in zip(rt["case_idx"], rt["direction"]):
                w = int(cases["week_index"].iat[ci])
                ring_cols = d.ring_t_cols[dd]
                in_u = np.flatnonzero((u_case == ci) & np.isin(u_col, ring_cols))
                S0r, N0r = self.week_s0[w, ring_cols].sum(), float(self.week_n0[w, ring_cols].sum())
                rec = {"case_idx": ci, "level": "ring", "unit": dd, "direction": dd, "truth": S0r / N0r,
                       "n_masked_cells": Nm_u[in_u].sum()}
                for name in num_u:
                    rn = S0r + (num_u[name][in_u] - S0w[in_u]).sum()
                    rd = N0r + (den_u[name][in_u] - N0w[in_u]).sum()
                    rec[f"est::{name}"] = rn / rd if rd > 0 else np.nan
                    rec[f"succ::{name}"] = (succ_u[name][in_u] * Nm_u[in_u]).sum() / max(Nm_u[in_u].sum(), 1)
                rows.append(rec)
            rf = pd.DataFrame(rows)
            feats = ring_feat.loc[list(zip(cases["week_index"].to_numpy()[rf["case_idx"]], rf["unit"])),
                                  RING_FEATURES].reset_index(drop=True)
            rf = pd.concat([rf, feats], axis=1)
            rf["m0_estimate"] = rf["est::M0_aucune"]
            for name in num_u:
                f = rf[["case_idx", "level", "unit", "direction", "truth", "m0_estimate", "n_masked_cells",
                        *RING_FEATURES]].copy()
                f["method"] = name
                f["estimate"] = rf[f"est::{name}"]
                f["success_rate"] = rf[f"succ::{name}"]
                frames.append(f)
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, ignore_index=True)
        info = cases.drop(columns=[c for c in ("direction",) if c in cases.columns])
        out = out.merge(info.reset_index().rename(columns={"index": "case_idx"}), on="case_idx", how="left")
        out["error"] = out["estimate"] - out["truth"]
        out["m0_error"] = out["m0_estimate"] - out["truth"]
        out["framework"] = fw
        out["stage"] = plan.name
        out["method_family"] = out["method"].str.split("_").str[0]
        wk = d.weeks.set_index("week_index")
        out["vacation_week_category"] = wk["vacation_week_category"].reindex(out["week_index"]).to_numpy()
        out["n_holidays"] = wk["n_holidays"].reindex(out["week_index"]).to_numpy()
        return out

    @staticmethod
    def _method_frame(base: pd.DataFrame, name: str, num, den, succ, knn: dict, sel) -> pd.DataFrame:
        f = base.copy()
        f["method"] = name
        with np.errstate(invalid="ignore", divide="ignore"):
            f["estimate"] = np.where(den > 0, num / den, np.nan)
        f["success_rate"] = succ
        f["knn_best_distance"] = knn.get("best_distance", np.full(len(sel), np.nan))[sel] if knn else np.nan
        f["knn_dispersion"] = knn.get("dispersion", np.full(len(sel), np.nan))[sel] if knn else np.nan
        return f

    def _daily_rows(self, batch, plan, fw, task_keys, S0d, N0d, Nm_d, dl_task, day_est) -> pd.DataFrame:
        d = self.d
        t_case, t_day, t_col = task_keys[:, 0], task_keys[:, 1], task_keys[:, 2]
        tgt = batch.seg_targets
        ok = pd.MultiIndex.from_arrays([t_case, t_col]).isin(pd.MultiIndex.from_arrays([tgt["case_idx"], tgt["col_t"]]))
        ok &= N0d > 0
        if not ok.any():
            return pd.DataFrame()
        base = pd.DataFrame({"case_id": batch.cases["case_id"].to_numpy()[t_case[ok]],
                             "period": batch.cases["period"].to_numpy()[t_case[ok]],
                             "iso_year": batch.cases["iso_year"].to_numpy()[t_case[ok]],
                             "iu_ac": d.t_segments[t_col[ok]], "direction": d.t_direction[t_col[ok]],
                             "date": d.days["date"].to_numpy()[t_day[ok]], "dow": d.days["dow"].to_numpy()[t_day[ok]],
                             "is_holiday": d.days["is_holiday"].to_numpy()[t_day[ok]],
                             "is_vacation_day": d.days["is_vacation_day"].to_numpy()[t_day[ok]],
                             "masked_hours": Nm_d[ok], "day_level": dl_task[ok], "truth": S0d[ok] / N0d[ok]})
        frames = []
        for name, (est, approach) in day_est.items():
            f = base.copy()
            f["method"] = name
            f["approach"] = approach
            f["estimate"] = est[ok]
            if approach == "daily_direct":
                f = f[f["day_level"]]
            frames.append(f)
        out = pd.concat(frames, ignore_index=True)
        out["error"] = out["estimate"] - out["truth"]
        out["scenario"] = batch.scenario.name
        out["family"] = batch.scenario.family
        out["framework"] = fw
        out["stage"] = plan.name
        return out


def shape_cell(hctx: HourlyContext, rows: np.ndarray, cols: np.ndarray, day_mean_profile: np.ndarray,
               pos: np.ndarray) -> np.ndarray:
    """Coefficient horaire = profil calendaire de l'heure / moyenne du profil sur la journée."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return hctx.prof_cal(rows, cols) / day_mean_profile[pos]


def _hourly_agg(name: str, approach: str, est: np.ndarray, truth: np.ndarray, period: np.ndarray,
                peak: np.ndarray, weekend: np.ndarray) -> pd.DataFrame:
    """Sommes d'erreurs horaires par (période, pointe, week-end) : MAE / RMSE / biais recombinables."""
    ok = np.isfinite(est)
    err = np.where(ok, est - truth, 0.0)
    key = pd.DataFrame({"period": period, "peak": peak, "weekend": weekend})
    agg = pd.DataFrame({"n_masked": 1, "n_ok": ok.astype(int), "sum_err": err, "sum_abs": np.abs(err),
                        "sum_sq": err ** 2})
    out = pd.concat([key, agg], axis=1).groupby(["period", "peak", "weekend"]).sum().reset_index()
    out["method"] = name
    out["hourly_approach"] = approach
    return out
