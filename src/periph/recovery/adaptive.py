"""Reconstruction adaptative des semaines admissibles, intégrée au pipeline de prévision (D23-D24).

Réutilise les méthodes de l'étude (`hourly_methods`, `daily_methods`) sans les dupliquer :

| nom (configuration)     | méthode de l'étude              | information utilisée                              |
|-------------------------|---------------------------------|---------------------------------------------------|
| interpolation           | M1_profil_interp                | résidus au profil avant / après l'interruption    |
| spatial                 | M2_d{profondeur}_{pondération}  | résidus des voisins observés à la même heure      |
| calendar_profile        | M3_profil_cal[_adj_semaine/jour]| profil calendaire ajusté au niveau observé        |
| knn (journalier direct) | M6/M7 (BehaviourSpec)           | K semaines passées au comportement le plus proche |
| calendar_coefficient    | D_calcoef                       | coefficient calendaire x niveau de la semaine     |
| weekly_direct           | W_calcoef_direct                | niveau hebdomadaire direct (estimateur publié)    |

Stratégie (ordre et seuils configurables) : une journée dont la part observée est inférieure à
`daily_direct.max_observed_share` reçoit une moyenne journalière directe (jamais 24 observations) ; les autres
heures manquantes reçoivent la première méthode horaire applicable (durée de l'interruption, voisins disponibles).

Date limite d'information : une semaine n'utilise que les observations antérieures à sa fin (interpolation bornée
à la fin de la semaine, KNN sur semaines strictement antérieures, ajustement de niveau sur la semaine elle-même) et
des paramètres ajustés sur `data.fit_rows` (antérieurs à la première prévision initiale). Le résultat d'une semaine
est donc identique pour toute date d'émission postérieure à sa fin : aucun cache par millésime n'est nécessaire.

Les observations ne sont jamais modifiées ; les fermetures ne sont jamais reconstruites ; les semaines non
admissibles et les semaines entières ne sont jamais reconstruites.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from periph.config import AdaptiveCoverageConfig, AdaptiveReconstructionConfig, Settings
from periph.recovery.config import RecoveryConfig, validate
from periph.recovery.daily_methods import BehaviourSpec, DailyContext
from periph.recovery.data import RecoveryData
from periph.recovery.hourly_methods import HourlyContext, NeighbourPool, _prev_next, calendar_keys
from periph.weekly.coverage_policy import ring_hour_weights, sufficient_days, week_admissibility

log = logging.getLogger(__name__)

HOURLY_CODES = {"interpolation": 1, "spatial": 2, "calendar_profile": 3}
DAILY_CODES = {"knn": 1, "calendar_coefficient": 2}
GAP_BINS = [0, 1, 6, 24, 72, np.inf]
GAP_LABELS = ["1h", "2-6h", "7-24h", "25-72h", ">72h"]
WEEK_KEYS = ["iso_year", "iso_week", "week_start", "week_end"]


def recovery_config(ar: AdaptiveReconstructionConfig, s: Settings) -> RecoveryConfig:
    """Paramètres des méthodes de l'étude, lus dans la configuration centrale (seule source de vérité)."""
    cp, sp, k, dd = ar.calendar_profile, ar.spatial, ar.knn, ar.daily_direct
    last_dev_year = min((s.periods.development_end - pd.Timedelta(days=1)).year, s.periods.backtest_start.year - 1)
    cfg = RecoveryConfig(
        mode="pipeline", seed=s.project.random_seed, pool_last_year=last_dev_year,
        min_fit_points=sp.min_fit_points, profile_min_count=cp.min_count,
        level_shrink_day_h=cp.shrink_day_hours, level_shrink_week_h=cp.shrink_week_hours,
        level_ratio_bounds=tuple(cp.ratio_bounds), spatial_depths=(sp.depth,), spatial_weightings=(sp.weighting,),
        topcorr_ks=(), topcorr_radius=sp.depth, day_available_min_coverage=dd.day_available_min_coverage,
        behaviour_min_common_days=k.min_common_days, hybrid_spatial_weight=k.spatial_blend_weight)
    validate(cfg)
    return cfg


def method_columns(ar: AdaptiveReconstructionConfig) -> dict[str, str]:
    """Nom configuré -> nom de la méthode horaire dans `HourlyContext.estimate_all`."""
    level = {"week": "M3_profil_cal_adj_semaine", "day": "M3_profil_cal_adj_jour", "none": "M3_profil_cal"}
    return {"interpolation": "M1_profil_interp", "spatial": f"M2_d{ar.spatial.depth}_{ar.spatial.weighting}",
            "calendar_profile": level[ar.calendar_profile.level_adjustment]}


def _sum_by(idx: np.ndarray, weights: np.ndarray | None, n: int) -> np.ndarray:
    return np.bincount(idx, weights=weights, minlength=n).astype("float64")


def reconstruct_adaptive(data: RecoveryData, cov: AdaptiveCoverageConfig, ar: AdaptiveReconstructionConfig,
                         legacy_min_spatial_share: float = 0.8,
                         params_fit_end: pd.Timestamp | None = None) -> dict[str, pd.DataFrame]:
    """Admissibilité, reconstruction et agrégats des tronçons-semaines et cercles-semaines.

    Renvoie les tables `segment_weeks`, `ring_weeks`, `segment_days`, `ring_days`, `cells` (valeurs horaires
    reconstruites, provenance), `method_usage` et `summary` (une ligne).
    """
    t_start = time.perf_counter()
    d = data
    kt = d.k_t
    obs = np.isfinite(kt)
    closed = d.closed_all[:, d.tcols] & ~obs
    n_t, n_s = kt.shape
    days, weeks = d.days, d.weeks
    d_start = days["first_row"].to_numpy()
    n_rows_day = days["n_rows"].to_numpy()
    n_hours_day = days["n_hours"].to_numpy()
    n_d, n_w = len(days), len(weeks)
    w_start = weeks["first_row"].to_numpy()
    w_end = w_start + weeks["n_rows"].to_numpy()
    wod = d.week_of_day
    dws = np.flatnonzero(np.r_[True, wod[1:] != wod[:-1]])
    truncated = weeks["truncated"].to_numpy(bool)
    expected = weeks["n_hours_expected"].to_numpy().astype("float64")

    # ------------------------------------------------------------ 1. admissibilité (observations réelles)
    obs_day = np.add.reduceat(obs.astype(np.int32), d_start, axis=0)
    closed_day = np.add.reduceat(closed.astype(np.int32), d_start, axis=0)
    open_day = n_rows_day[:, None] - closed_day
    suff = sufficient_days(obs_day, n_hours_day, cov)
    full_missing = (obs_day == 0) & (open_day > 0)
    n_suff_w = np.add.reduceat(suff.astype(np.int32), dws, axis=0)
    n_full_w = np.add.reduceat(full_missing.astype(np.int32), dws, axis=0)
    n_partial_w = np.add.reduceat(((obs_day > 0) & (obs_day < open_day)).astype(np.int32), dws, axis=0)
    n_obs_w = np.add.reduceat(obs_day, dws, axis=0)
    n_closed_w = np.add.reduceat(closed_day, dws, axis=0)
    adm, reason = week_admissibility(n_suff_w, n_obs_w, truncated, cov, n_full_w,
                                     ar.allow_full_day_reconstruction)
    sum_obs_day = np.add.reduceat(np.where(obs, kt, 0.0), d_start, axis=0)

    # ------------------------------------------------------------ 2. méthodes horaires
    rcfg = recovery_config(ar, d.settings)
    names = method_columns(ar)
    target = ~obs & ~closed & adm[d.week_of_row]
    rows, cols = np.nonzero(target)
    n_c = len(rows)
    t0 = time.perf_counter()
    pool = NeighbourPool.build(d, ar.spatial.depth)
    hctx = HourlyContext(d, rcfg, d.k_all, pool, calendar_keys(d, ar.calendar_profile.features))
    fit_seconds = time.perf_counter() - t0
    if n_c:
        limit = w_end[d.week_of_row[rows]]                     # première ligne non disponible (fin de semaine)
        est = hctx.estimate_all(rows, cols, limit)
        prev, nxt = _prev_next(d.k_all, d.tcols[cols], rows)
        nxt_eff = np.where((nxt < 0) | (nxt >= limit), limit, nxt)
        gap = (nxt_eff - prev - 1).astype(np.int64)            # durée connue à la fin de la semaine
        w_sp = hctx.spatial[names["spatial"]][0]
        nbc = pool.cols[cols]
        vals = d.k_all[rows[:, None], np.where(nbc >= 0, nbc, 0)]
        n_nb = (np.isfinite(vals) & (w_sp[cols] > 0) & (nbc >= 0)).sum(axis=1)
        del vals, nbc
    else:
        est = {v: np.zeros(0) for v in names.values()}
        gap = np.zeros(0, np.int64)
        n_nb = np.zeros(0, np.int64)
    code = np.zeros(n_c, np.int8)
    value = np.full(n_c, np.nan)
    for m in ar.hourly_methods:
        v = est[names[m]]
        ok = (code == 0) & np.isfinite(v)
        max_gap = ar.max_gap_hours.get(m)
        if max_gap is not None:
            ok &= gap <= max_gap
        if m == "spatial":
            ok &= n_nb >= ar.spatial.min_available_neighbours
        code[ok] = HOURLY_CODES[m]
        value[ok] = v[ok]
    hourly_seconds = time.perf_counter() - t0 - fit_seconds

    # ------------------------------------------------------------ 3. moyennes journalières directes
    t1 = time.perf_counter()
    day_of_cell = d.day_of_row[rows]
    flat = day_of_cell * n_s + cols
    dd = ar.daily_direct
    day_level = (dd.enabled & adm[wod] & (open_day > 0) & (obs_day < open_day)
                 & (obs_day < dd.max_observed_share * n_hours_day[:, None]))
    dl_d, dl_s = np.nonzero(day_level)
    direct_code = np.zeros((n_d, n_s), np.int8)
    direct_val = np.full((n_d, n_s), np.nan)
    dctx = DailyContext(d, rcfg, d.k_all)
    if len(dl_d):
        sp_v = est[names["spatial"]]
        sp_ok = np.isfinite(sp_v)
        sp_sum = _sum_by(flat[sp_ok], sp_v[sp_ok], n_d * n_s).reshape(n_d, n_s)
        sp_n = _sum_by(flat[sp_ok], None, n_d * n_s).reshape(n_d, n_s)
        with np.errstate(invalid="ignore", divide="ignore"):
            spatial_daily = ((sum_obs_day + sp_sum) / (obs_day + sp_n))[dl_d, dl_s]
        k = ar.knn
        spec = BehaviourSpec("knn_spatial" if k.spatial_blend_weight > 0 else "knn", k.distance, k.k, k.weighting,
                             k.calendar_filter, k.adjust_level, k.window_weeks)
        candidates = {}
        if "knn" in dd.methods:
            dest, ddiag = dctx.estimate(dl_d, dl_s, "realtime", [spec], spatial_daily, include_baselines=False)
            knn = dest[spec.name]
            knn[~np.isfinite(ddiag[f"{spec.name}__best_distance"])] = np.nan   # KNN en échec : pas de spatial seul
            candidates["knn"] = knn
        if "calendar_coefficient" in dd.methods:
            candidates["calendar_coefficient"] = (dctx.coefficient(dl_d, dl_s)
                                                  * dctx.weekly_level_calcoef(wod[dl_d], dl_s))
        lo, hi = d.settings.quality.k_min, d.settings.quality.k_max
        chosen = np.zeros(len(dl_d), np.int8)
        val = np.full(len(dl_d), np.nan)
        for m in dd.methods:
            v = candidates[m]
            ok = (chosen == 0) & np.isfinite(v)
            chosen[ok] = DAILY_CODES[m]
            val[ok] = np.clip(v[ok], lo, hi)
        direct_code[dl_d, dl_s] = chosen
        direct_val[dl_d, dl_s] = val
    daily_seconds = time.perf_counter() - t1
    direct_ok = direct_code > 0

    # ------------------------------------------------------------ 4. agrégats tronçon x jour / semaine
    in_direct = direct_ok[day_of_cell, cols] if n_c else np.zeros(0, bool)
    rec_ok = ~in_direct & (code > 0)
    failed = ~in_direct & (code == 0)
    rec_sum_day = _sum_by(flat[rec_ok], value[rec_ok], n_d * n_s).reshape(n_d, n_s)
    rec_n_day = _sum_by(flat[rec_ok], None, n_d * n_s).reshape(n_d, n_s)
    fail_day = _sum_by(flat[failed], None, n_d * n_s).reshape(n_d, n_s)
    sum_day = np.where(direct_ok, direct_val * open_day, sum_obs_day + rec_sum_day)
    n_day = np.where(direct_ok, open_day, obs_day + rec_n_day).astype("float64")
    adm_day = adm[wod]
    with np.errstate(invalid="ignore", divide="ignore"):
        day_obs_mean = np.where(obs_day > 0, sum_obs_day / obs_day, np.nan)
        day_adapt_mean = np.where(adm_day & (n_day > 0), sum_day / n_day, np.nan)
    s_w = np.add.reduceat(sum_day, dws, axis=0)
    n_rec_w = np.add.reduceat(n_day, dws, axis=0)
    so_w = np.add.reduceat(sum_obs_day, dws, axis=0)
    open_w = expected[:, None] - n_closed_w
    with np.errstate(invalid="ignore", divide="ignore"):
        k_obs_w = np.where(n_obs_w > 0, so_w / n_obs_w, np.nan)
        k_adapt_w = np.where(adm & (n_rec_w > 0), s_w / n_rec_w, np.nan)
        residual = np.where(adm, n_rec_w / open_w, n_obs_w / open_w)
    week_of_cell = d.week_of_row[rows]
    wflat = week_of_cell * n_s + cols
    counts = {}
    for m, c in HOURLY_CODES.items():
        counts[f"n_cells_{m}"] = _sum_by(wflat[rec_ok & (code == c)], None, n_w * n_s).reshape(n_w, n_s)
    counts["n_cells_failed"] = np.add.reduceat(fail_day, dws, axis=0)
    for m, c in DAILY_CODES.items():
        sel = direct_code == c
        counts[f"n_days_{m}"] = np.add.reduceat(sel.astype(np.int32), dws, axis=0)
        counts[f"sumsq_hours_{m}"] = np.add.reduceat(np.where(sel, open_day.astype("float64") ** 2, 0.0), dws, axis=0)
    counts["n_hours_daily_direct"] = np.add.reduceat(np.where(direct_ok, open_day, 0), dws, axis=0)
    counts["n_observed_hours_in_direct_days"] = np.add.reduceat(np.where(direct_ok, obs_day, 0), dws, axis=0)
    max_gap = np.zeros(n_w * n_s, np.int64)
    if n_c:
        np.maximum.at(max_gap, wflat, gap)
    n_missing_cells = _sum_by(wflat, None, n_w * n_s)
    with np.errstate(invalid="ignore", divide="ignore"):
        nb_share = np.where(n_missing_cells > 0, _sum_by(wflat[n_nb >= ar.spatial.min_available_neighbours], None,
                                                         n_w * n_s) / n_missing_cells, np.nan).reshape(n_w, n_s)
    k_wdirect = np.full((n_w, n_s), np.nan)
    if ar.weekly_direct:
        ww, ss = np.nonzero(adm)
        lev = dctx.weekly_level_calcoef(ww, ss) if len(ww) else np.zeros(0)
        complete = n_obs_w[ww, ss] >= open_w[ww, ss]
        k_wdirect[ww, ss] = np.where(complete, k_obs_w[ww, ss], lev)

    wk = weeks[WEEK_KEYS].reset_index(drop=True)
    info_limit = pd.DatetimeIndex(wk["week_start"]) + pd.Timedelta(days=7)
    fit_end = pd.Timestamp(params_fit_end) if params_fit_end is not None else pd.NaT
    seg = pd.DataFrame({
        "approach": "segment",
        "unit_id": np.tile(d.t_segments.astype(np.int64).astype(str), n_w),
        "direction": np.tile(d.t_direction, n_w),
        **{c: np.repeat(wk[c].to_numpy(), n_s) for c in WEEK_KEYS},
        "n_hours_expected": np.repeat(expected, n_s).astype(np.int32),
        "truncated": np.repeat(truncated, n_s),
        "n_observed_hours": n_obs_w.ravel(), "n_closed_hours": n_closed_w.ravel(),
        "raw_coverage": (n_obs_w / expected[:, None]).ravel(),
        "n_sufficient_days": n_suff_w.ravel(), "n_full_missing_days": n_full_w.ravel(),
        "n_partial_days": n_partial_w.ravel(), "max_gap_hours": max_gap,
        "share_missing_with_neighbours": nb_share.ravel(),
        "admissible": adm.ravel(), "admissibility_reason": reason.ravel(),
        **{k: v.ravel() for k, v in counts.items()},
        "residual_coverage": residual.ravel(),
        "k_mean_observed": k_obs_w.ravel(), "k_mean_adaptive": k_adapt_w.ravel(),
        "k_mean_weekly_direct": k_wdirect.ravel(),
        "information_limit_local": np.repeat(info_limit.to_numpy(), n_s),
        "params_fit_end_local": fit_end,
    })

    # ------------------------------------------------------------ 5. cercles
    seg_level = np.nanmean(hctx.profile[d.tcols], axis=1)
    ring_frames, ring_day_frames = [], []
    for direction in d.directions:
        rc = d.ring_t_cols[direction]
        share_h = obs[:, rc].mean(axis=1)
        wts = ring_hour_weights(share_h, cov)
        eq_day = np.add.reduceat(wts, d_start)
        bin_day = np.add.reduceat((share_h > 0).astype("float64"), d_start)
        leg_day = np.add.reduceat((share_h >= legacy_min_share_eps(legacy_min_spatial_share)).astype("float64"), d_start)
        r_suff = sufficient_days(eq_day[:, None], n_hours_day, cov)[:, 0]
        r_full = eq_day <= 0
        r_nsuff = np.add.reduceat(r_suff.astype(np.int32), dws)
        r_nfull = np.add.reduceat(r_full.astype(np.int32), dws)
        r_obs = n_obs_w[:, rc].sum(axis=1)
        r_adm, r_reason = week_admissibility(r_nsuff, r_obs, truncated, cov, r_nfull, ar.allow_full_day_reconstruction)
        lvl = seg_level[rc]
        share = lvl / np.nanmean(lvl)
        use = adm[:, rc] & np.isfinite(k_adapt_w[:, rc]) & np.isfinite(share)[None, :]
        n_use = use.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            sh_mean = np.where(use, share[None, :], 0.0).sum(axis=1) / n_use
            k_r = np.where(r_adm & (n_use > 0),
                           np.where(use, k_adapt_w[:, rc], 0.0).sum(axis=1) / n_use / sh_mean, np.nan)
            use_wd = use & np.isfinite(k_wdirect[:, rc])
            n_wd = use_wd.sum(axis=1)
            sh_wd = np.where(use_wd, share[None, :], 0.0).sum(axis=1) / n_wd
            k_rwd = np.where(r_adm & (n_wd > 0),
                             np.where(use_wd, k_wdirect[:, rc], 0.0).sum(axis=1) / n_wd / sh_wd, np.nan)
            r_cells_exp = (expected[:, None] - n_closed_w[:, rc]).sum(axis=1)
            r_res = np.where(use, n_rec_w[:, rc], 0.0).sum(axis=1) / r_cells_exp
            k_ro = so_w[:, rc].sum(axis=1) / r_obs
        frame = pd.DataFrame({
            "approach": "ring", "unit_id": direction, "direction": direction, **{c: wk[c].to_numpy() for c in WEEK_KEYS},
            "n_hours_expected": expected.astype(np.int32), "truncated": truncated, "n_segments": len(rc),
            "n_observed_hours": r_obs, "n_closed_hours": n_closed_w[:, rc].sum(axis=1),
            "raw_coverage": r_obs / (expected * len(rc)),
            "equivalent_observed_hours": np.add.reduceat(eq_day, dws),
            "hours_any_segment_observed": np.add.reduceat(bin_day, dws),
            "hours_share_ge_legacy": np.add.reduceat(leg_day, dws),
            "n_sufficient_days": r_nsuff, "n_full_missing_days": r_nfull,
            "admissible": r_adm, "admissibility_reason": r_reason,
            "n_segments_used": n_use, "share_segments_used": n_use / len(rc),
            **{k: np.where(use, v[:, rc], 0).sum(axis=1) for k, v in counts.items()},
            "max_gap_hours": np.where(use, max_gap.reshape(n_w, n_s)[:, rc], 0).max(axis=1),
            "residual_coverage": r_res, "k_mean_observed": k_ro, "k_mean_adaptive": k_r,
            "k_mean_weekly_direct": k_rwd if ar.weekly_direct else np.nan,
            "information_limit_local": info_limit.to_numpy(), "params_fit_end_local": fit_end,
        })
        ring_frames.append(frame)
        ring_day_frames.append(pd.DataFrame({
            "date": days["date"].to_numpy(), "direction": direction, "n_hours": n_hours_day,
            "equivalent_observed_hours": eq_day, "hours_any_segment_observed": bin_day,
            "hours_share_ge_legacy": leg_day, "sufficient": r_suff}))
    ring = pd.concat(ring_frames, ignore_index=True)

    # ------------------------------------------------------------ 6. journées, cellules, usage des méthodes
    status = np.select(
        [~adm_day, open_day <= 0, direct_code == DAILY_CODES["knn"], direct_code == DAILY_CODES["calendar_coefficient"],
         fail_day > 0, rec_n_day > 0],
        ["week_not_admissible", "closed_all_day", "daily_direct_knn", "daily_direct_calendar_coefficient",
         "incomplete", "hourly_reconstruction"], default="observed_complete")
    seg_days = pd.DataFrame({
        "date": np.repeat(days["date"].to_numpy(), n_s), "week_start": np.repeat(wk["week_start"].to_numpy()[wod], n_s),
        "unit_id": np.tile(d.t_segments.astype(np.int64).astype(str), n_d), "direction": np.tile(d.t_direction, n_d),
        "n_hours": np.repeat(n_hours_day, n_s), "n_observed_hours": obs_day.ravel(),
        "n_closed_hours": closed_day.ravel(), "sufficient": suff.ravel(), "day_status": status.ravel(),
        "n_hours_reconstructed_hourly": rec_n_day.ravel(), "n_hours_failed": fail_day.ravel(),
        "k_mean_observed": day_obs_mean.ravel(), "k_mean_adaptive": day_adapt_mean.ravel()})
    labels = np.array(["none"] + list(HOURLY_CODES))
    cells = pd.DataFrame({
        "ts_utc": d.grid.times_utc[rows[rec_ok]], "iu_ac": d.t_segments[cols[rec_ok]].astype(np.int64),
        "k_reconstructed": value[rec_ok].astype("float32"),
        "method": pd.Categorical(labels[code[rec_ok]], categories=list(HOURLY_CODES)),
        "gap_hours": gap[rec_ok].astype(np.int32), "n_neighbours_observed": n_nb[rec_ok].astype(np.int16)})
    gap_class = pd.cut(gap, GAP_BINS, labels=GAP_LABELS)
    method_lbl = np.where(in_direct, "daily_direct", labels[code])
    usage = (pd.DataFrame({"gap_class": gap_class, "method": method_lbl})
             .value_counts().rename("n_cells").reset_index().sort_values(["gap_class", "method"]))
    daily_usage = pd.DataFrame({"gap_class": "full_or_mostly_missing_day",
                                "method": [f"daily_direct_{m}" for m in DAILY_CODES] + ["daily_direct_failed"],
                                "n_cells": [int((direct_code == c).sum()) for c in DAILY_CODES.values()]
                                + [int((day_level & ~direct_ok).sum())]})
    usage = pd.concat([usage.assign(unit="hourly_cells"), daily_usage.assign(unit="segment_days")], ignore_index=True)
    summary = pd.DataFrame([{
        "n_segments": n_s, "n_weeks": n_w, "segment_weeks_admissible": int(adm.sum()),
        "ring_weeks_admissible": int(ring["admissible"].sum()), "cells_to_reconstruct": n_c,
        "cells_reconstructed_hourly": int(rec_ok.sum()), "cells_failed": int(failed.sum()),
        "cells_in_daily_direct_days": int(in_direct.sum()), "daily_direct_days": int(direct_ok.sum()),
        "params_fit_end_local": fit_end, "fit_seconds": round(fit_seconds, 1),
        "hourly_seconds": round(hourly_seconds, 1), "daily_seconds": round(daily_seconds, 1),
        "total_seconds": round(time.perf_counter() - t_start, 1)}])
    log.info("Reconstruction adaptative : %d tronçons-semaines admissibles, %s cellules horaires, %d journées "
             "directes, %d cellules en échec (%.1f s)", int(adm.sum()), f"{int(rec_ok.sum()):,}", int(direct_ok.sum()),
             int(failed.sum()), time.perf_counter() - t_start)
    return {"segment_weeks": seg, "ring_weeks": ring, "segment_days": seg_days,
            "ring_days": pd.concat(ring_day_frames, ignore_index=True), "cells": cells, "method_usage": usage,
            "summary": summary}


def legacy_min_share_eps(share: float) -> float:
    """Seuil de l'ancien filtre spatial (indicateur publié pour comparaison uniquement)."""
    return share - 1e-9
