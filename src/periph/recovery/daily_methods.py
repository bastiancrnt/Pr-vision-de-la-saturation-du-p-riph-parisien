"""Reconstruction DIRECTE de moyennes journalières (approche 2) pour les journées manquantes.

Une journée « disponible » a une couverture >= `day_available_min_coverage` dans le tableau masqué ; seules
ces journées servent de candidates, de dimensions de distance ou d'ancrage de niveau. Une moyenne journalière
estimée ici n'est jamais présentée comme 24 observations horaires : sa provenance est `daily_direct`.

| méthode                        | information                                                          |
|--------------------------------|----------------------------------------------------------------------|
| M4_chrono_w{n} / w_all         | même jour de semaine des n semaines les plus proches                  |
| M5_cal_k{K}                    | K jours historiques au même type de jour, vacances, catégorie, saison |
| M6_{dist}_k{K}_{agg}           | K semaines au comportement le plus proche sur les jours observés      |
| M7_cal / _adj / _adj_win / _sp | M6 retenue + filtre calendaire, ajustement de niveau, fenêtre, spatial|
| D_calcoef                      | niveau hebdo (jours disponibles / coefficients calendaires) x coef    |

Cadres : `historical` (toutes semaines autorisées sauf la semaine cible) ; `realtime` (semaines strictement
antérieures à la semaine cible ; les autres jours de la semaine cible restent utilisables).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from periph.recovery.config import RecoveryConfig
from periph.recovery.data import RecoveryData

EPS = 1e-3


@dataclass(frozen=True)
class BehaviourSpec:
    name: str
    distance: str
    k: int
    agg: str                  # simple | weighted
    calendar_filter: bool = False
    adjust_level: bool = False
    window_weeks: int | None = None


class DailyContext:
    def __init__(self, data: RecoveryData, cfg: RecoveryConfig, km: np.ndarray) -> None:
        self.d, self.cfg = data, cfg
        kt = km[:, data.tcols]
        d_start, _ = data.day_bounds
        fin = np.isfinite(kt)
        self.day_n = np.add.reduceat(fin.astype(np.int32), d_start, axis=0)
        s = np.add.reduceat(np.where(fin, kt, 0.0), d_start, axis=0)
        n_hours = data.days["n_hours"].to_numpy()[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            self.day_mean = np.where(self.day_n >= cfg.day_available_min_coverage * n_hours,
                                     s / np.maximum(self.day_n, 1), np.nan)
        days = data.days
        self.dow = days["dow"].to_numpy()
        self.wk = data.week_of_day
        n_w = len(data.weeks)
        self.day_at = np.full((n_w, 7), -1, dtype=np.int64)
        self.day_at[self.wk, self.dow] = np.arange(len(days))
        safe = np.maximum(self.day_at, 0)
        self.wk_day = np.where((self.day_at >= 0)[:, :, None], self.day_mean[safe], np.nan)   # (W, 7, S)
        self.daytype = days["day_type_code"].to_numpy()
        self.vac = days["vac_code"].to_numpy()
        self.vac_cat = days["vac_cat_code"].to_numpy()
        self.season = days["season_code"].to_numpy()
        self.doy = days["doy"].to_numpy()
        self.year = days["year"].to_numpy()
        self.n_hours = days["n_hours"].to_numpy().astype(float)
        self.wk_daytype = np.where(self.day_at >= 0, self.daytype[safe], -1)
        self.wk_vac = np.where(self.day_at >= 0, self.vac[safe], -1)
        self.pool_ok_week = (data.weeks["iso_year"].to_numpy() <= cfg.pool_last_year) & ~data.weeks["truncated"].to_numpy()
        self._fit_coefficients(data)

    # ------------------------------------------------------------------ coefficients calendaires
    def _fit_coefficients(self, data: RecoveryData) -> None:
        """c = moyenne du jour / moyenne de la semaine (pondérée par les heures), semaines complètes de la
        période d'ajustement ; moyenne par (tronçon, type de jour, vacances), repli (tronçon, type de jour)."""
        w_first = data.weeks["first_row"].to_numpy()
        fit_week = data.fit_rows[w_first] & ~data.weeks["truncated"].to_numpy()
        hrs = np.where(self.day_at >= 0, self.n_hours[np.maximum(self.day_at, 0)], 0.0)[:, :, None]
        complete = np.isfinite(self.wk_day).all(axis=1) & fit_week[:, None]                    # (W, S)
        with np.errstate(invalid="ignore", divide="ignore"):
            wmean = (np.nan_to_num(self.wk_day) * hrs).sum(axis=1) / hrs.sum(axis=1)
            coef = self.wk_day / wmean[:, None, :]
        coef = np.where(complete[:, None, :], coef, np.nan)
        n_s = coef.shape[2]
        self.coef_tables = []
        for key in (self.wk_daytype * 2 + self.wk_vac, self.wk_daytype):
            n_keys = 16
            kk = np.broadcast_to(key[:, :, None], coef.shape)
            jj = np.broadcast_to(np.arange(n_s)[None, None, :], coef.shape)
            ok = np.isfinite(coef) & (kk >= 0)
            idx = kk[ok] * n_s + jj[ok]
            s = np.bincount(idx, weights=coef[ok], minlength=n_keys * n_s).reshape(n_keys, n_s)
            c = np.bincount(idx, minlength=n_keys * n_s).reshape(n_keys, n_s)
            with np.errstate(invalid="ignore", divide="ignore"):
                self.coef_tables.append(np.where(c >= 3, s / np.maximum(c, 1), np.nan))

    def coefficient(self, day: np.ndarray, j: np.ndarray) -> np.ndarray:
        out = self.coef_tables[0][self.daytype[day] * 2 + self.vac[day], j]
        alt = self.coef_tables[1][self.daytype[day], j]
        return np.where(np.isfinite(out), out, alt)

    def weekly_level_calcoef(self, w: np.ndarray, j: np.ndarray) -> np.ndarray:
        """Niveau hebdomadaire direct : sum n_d m_d / sum n_d c_d sur les jours disponibles de la semaine."""
        days = self.day_at[w]                                        # (n, 7)
        safe = np.maximum(days, 0)
        m = np.where(days >= 0, self.day_mean[safe, j[:, None]], np.nan)
        c = self.coefficient(safe.ravel(), np.repeat(j, 7)).reshape(days.shape)
        n = np.where(days >= 0, self.n_hours[safe], 0.0)
        ok = np.isfinite(m) & np.isfinite(c)
        num = np.where(ok, n * m, 0.0).sum(axis=1)
        den = np.where(ok, n * c, 0.0).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)

    # ------------------------------------------------------------------ estimations
    def estimate(self, day: np.ndarray, j: np.ndarray, framework: str,
                 behaviour_specs: list[BehaviourSpec], spatial_daily: np.ndarray | None,
                 include_baselines: bool = True) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Moyenne journalière estimée par méthode pour chaque tâche (jour, tronçon) ; diagnostics KNN."""
        cfg = self.cfg
        w = self.wk[day]
        dow = self.dow[day]
        out: dict[str, np.ndarray] = {}
        diag: dict[str, np.ndarray] = {}
        if include_baselines:
            for n in cfg.chrono_windows_weeks:
                out[f"M4_chrono_w{n if n else 'all'}"] = self._chrono(w, dow, j, n, framework)
            for k in cfg.calendar_ks:
                est, lvl = self._calendar(day, j, k, framework)
                out[f"M5_cal_k{k}"] = est
                diag[f"M5_cal_k{k}__level"] = lvl
            lev = self.weekly_level_calcoef(w, j)
            out["D_calcoef"] = self.coefficient(day, j) * lev
        if behaviour_specs:
            est, dg = self._behaviour(day, j, framework, behaviour_specs)
            out.update(est)
            diag.update(dg)
            sp_specs = [s for s in behaviour_specs if s.name.endswith("_spatial")]
            for s in sp_specs:
                base = out[s.name]
                if spatial_daily is not None:
                    a = cfg.hybrid_spatial_weight
                    out[s.name] = np.where(np.isfinite(base) & np.isfinite(spatial_daily),
                                           (1 - a) * base + a * spatial_daily,
                                           np.where(np.isfinite(base), base, spatial_daily))
        return out, diag

    def _chrono(self, w: np.ndarray, dow: np.ndarray, j: np.ndarray, n: int | None, framework: str) -> np.ndarray:
        n_w = self.wk_day.shape[0]
        col = self.wk_day[:, :, :]
        if n is None:
            vals = np.where(self.pool_ok_week[:, None, None], col, np.nan)
            fin = np.isfinite(vals)
            s = np.cumsum(np.where(fin, vals, 0.0), axis=0)
            c = np.cumsum(fin, axis=0)
            if framework == "realtime":
                wm1 = np.maximum(w - 1, 0)
                ss, cc = s[wm1, dow, j], c[wm1, dow, j]
                ss, cc = np.where(w > 0, ss, 0.0), np.where(w > 0, cc, 0)
            else:
                own = vals[w, dow, j]
                ss = s[-1, dow, j] - np.where(np.isfinite(own), own, 0.0)
                cc = c[-1, dow, j] - np.isfinite(own)
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(cc > 0, ss / np.maximum(cc, 1), np.nan)
        offs = np.arange(1, n + 1)
        offs = -offs if framework == "realtime" else np.r_[-offs, offs]
        ww = w[:, None] + offs[None, :]
        inside = (ww >= 0) & (ww < n_w)
        wc = np.clip(ww, 0, n_w - 1)
        v = np.where(inside & self.pool_ok_week[wc], self.wk_day[wc, dow[:, None], j[:, None]], np.nan)
        fin = np.isfinite(v)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(fin.any(axis=1), np.where(fin, v, 0.0).sum(axis=1) / np.maximum(fin.sum(axis=1), 1), np.nan)

    def _pool_days(self, w: int, framework: str) -> np.ndarray:
        ok = self.pool_ok_week[self.wk]
        return ok & ((self.wk < w) if framework == "realtime" else (self.wk != w))

    def _calendar(self, day: np.ndarray, j: np.ndarray, k: int, framework: str) -> tuple[np.ndarray, np.ndarray]:
        est = np.full(len(day), np.nan)
        lvl = np.full(len(day), -1.0)
        for i, (u, jj) in enumerate(zip(day, j)):
            pool = self._pool_days(self.wk[u], framework) & np.isfinite(self.day_mean[:, jj])
            same_type = pool & (self.daytype == self.daytype[u])
            levels = [same_type & (self.vac == self.vac[u]) & (self.vac_cat == self.vac_cat[u]) & (self.season == self.season[u]),
                      same_type & (self.vac == self.vac[u]) & (self.season == self.season[u]),
                      same_type & (self.vac == self.vac[u]),
                      same_type]
            chosen, li = None, -1
            for li, cand in enumerate(levels):
                if cand.sum() >= k:
                    chosen = cand
                    break
            if chosen is None:
                li = next((x for x, c in enumerate(levels) if c.any()), -1)
                if li < 0:
                    continue
                chosen = levels[li]
            idx = np.flatnonzero(chosen)
            dd = np.abs(self.doy[idx] - self.doy[u])
            score = np.minimum(dd, 365 - dd) * 10 + np.abs(self.year[idx] - self.year[u])
            top = idx[np.argsort(score, kind="stable")[:k]]
            est[i] = self.day_mean[top, jj].mean()
            lvl[i] = li
        return est, lvl

    def _behaviour(self, day: np.ndarray, j: np.ndarray, framework: str,
                   specs: list[BehaviourSpec]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        cfg = self.cfg
        n = len(day)
        est = {s.name: np.full(n, np.nan) for s in specs}
        diag = {f"{s.name}__{x}": np.full(n, np.nan) for s in specs for x in ("best_distance", "dispersion", "n_candidates")}
        weeks_idx = np.arange(self.wk_day.shape[0])
        needed = {s.distance for s in specs}
        for i, (u, jj) in enumerate(zip(day, j)):
            w, dw = self.wk[u], self.dow[u]
            W7 = self.wk_day[:, :, jj]
            t = W7[w].copy()
            t[dw] = np.nan
            pool = self.pool_ok_week & np.isfinite(W7[:, dw])
            pool &= (weeks_idx < w) if framework == "realtime" else (weeks_idx != w)
            cand = np.flatnonzero(pool)
            if not len(cand):
                continue
            C = W7[cand]
            common = np.isfinite(t)[None, :] & np.isfinite(C)
            common[:, dw] = False
            nc = common.sum(axis=1)
            keep = nc >= cfg.behaviour_min_common_days
            if not keep.any():
                continue
            cand, C, common, nc = cand[keep], C[keep], common[keep], nc[keep]
            tt = np.where(common, t[None, :], 0.0)
            cc = np.where(common, C, 0.0)
            mT, mC = tt.sum(1) / nc, cc.sum(1) / nc
            dist = {}
            with np.errstate(invalid="ignore", divide="ignore"):
                if "euclid" in needed:
                    dist["euclid"] = np.sqrt(((tt - cc) ** 2).sum(1) / nc)
                if "mae" in needed:
                    dist["mae"] = np.abs(tt - cc).sum(1) / nc
                if needed & {"norm", "combo"}:
                    shape = np.where(common, np.abs(t[None, :] / mT[:, None] - C / mC[:, None]), 0.0).sum(1) / nc
                    dist["norm"] = shape
                    dist["combo"] = np.abs(np.log(mT / mC)) + shape
            target_type, target_vac = self.daytype[u], self.vac[u]
            v_all = C[:, dw]
            for s in specs:
                ok = np.isfinite(dist[s.distance])
                if s.calendar_filter:
                    ok &= (self.wk_daytype[cand, dw] == target_type) & (self.wk_vac[cand, dw] == target_vac)
                if s.window_weeks is not None:
                    ok &= np.abs(cand - w) <= s.window_weeks
                if not ok.any():
                    continue
                sel = np.flatnonzero(ok)
                order = sel[np.argsort(dist[s.distance][sel], kind="stable")[:s.k]]
                v = v_all[order]
                if s.adjust_level:
                    with np.errstate(invalid="ignore", divide="ignore"):
                        v = v * np.clip(mT[order] / mC[order], *cfg.level_ratio_bounds)
                dd = dist[s.distance][order]
                wts = 1.0 / (dd + EPS) if s.agg == "weighted" else np.ones(len(v))
                est[s.name][i] = float((wts * v).sum() / wts.sum())
                diag[f"{s.name}__best_distance"][i] = dd[0]
                diag[f"{s.name}__dispersion"][i] = float(np.std(v)) if len(v) > 1 else 0.0
                diag[f"{s.name}__n_candidates"][i] = len(sel)
        return est, diag


def behaviour_grid(cfg: RecoveryConfig) -> list[BehaviourSpec]:
    """Grille de criblage M6 (distances x K x agrégation)."""
    return [BehaviourSpec(f"M6_{dist}_k{k}_{agg}", dist, k, agg)
            for dist in cfg.behaviour_distances for k in cfg.behaviour_ks for agg in ("simple", "weighted")]


def hybrid_specs(base: BehaviourSpec, cfg: RecoveryConfig) -> list[BehaviourSpec]:
    """Variantes M7 construites sur la meilleure variante M6 du criblage (développement uniquement)."""
    kw = dict(distance=base.distance, k=base.k, agg=base.agg)
    return [BehaviourSpec("M7_cal", calendar_filter=True, **kw),
            BehaviourSpec("M7_cal_adj", calendar_filter=True, adjust_level=True, **kw),
            BehaviourSpec(f"M7_cal_adj_win{cfg.hybrid_window_weeks}", calendar_filter=True, adjust_level=True,
                          window_weeks=cfg.hybrid_window_weeks, **kw),
            BehaviourSpec("M7_cal_adj_spatial", calendar_filter=True, adjust_level=True, **kw)]


def spec_from_name(name: str) -> BehaviourSpec:
    """M6_{dist}_k{K}_{agg} -> spécification."""
    _, dist, k, agg = name.split("_")
    return BehaviourSpec(name, dist, int(k[1:]), agg)


def specs_frame(specs: list[BehaviourSpec]) -> pd.DataFrame:
    return pd.DataFrame([s.__dict__ for s in specs])
