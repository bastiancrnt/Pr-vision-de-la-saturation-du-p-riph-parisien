"""Méthodes de reconstruction horaire (M1 temporelle, M2 spatiale, M3 profil historique).

Chaque méthode estime k aux seules cellules demandées (lignes, colonnes cibles) : aucune matrice complète
n'est produite. Paramètres (profils, coefficients, corrélations) ajustés sur `fit_rows` du tableau MASQUÉ :
les valeurs masquées n'interviennent jamais dans leur propre estimation.

| méthode                    | information                                            | cadre temps réel     |
|----------------------------|--------------------------------------------------------|----------------------|
| M1_lineaire                | k avant / après l'interruption (même tronçon)          | après <= fin semaine |
| M1_profil_interp           | profil hebdo + interpolation des résidus avant / après | idem                 |
| M2_d{D}_{pondération}      | résidus des voisins |d| <= D à la même heure x beta    | oui                  |
| M2_topcorr{k}              | k voisins les plus corrélés (résidus) du rayon élargi  | oui                  |
| M3_profil_hebdo            | profil tronçon x jour x heure                          | oui                  |
| M3_profil_cal              | profil tronçon x type de jour x vacances x saison x h  | oui                  |
| M3_profil_cal_adj_jour     | idem, niveau ajusté sur les heures observées du jour   | oui                  |
| M3_profil_cal_adj_semaine  | idem, niveau ajusté sur les heures observées semaine   | oui                  |
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from periph.analysis.spatial_correlation import pearson_columnwise
from periph.profiles import fit_profile
from periph.recovery.config import RecoveryConfig
from periph.recovery.data import RecoveryData


@dataclass
class NeighbourPool:
    """Voisins candidats de chaque tronçon cible (rayon élargi), colonnes dans k_all, -1 = vide."""

    cols: np.ndarray    # (S_t, M)
    dist: np.ndarray    # (S_t, M) distance signée (0 si vide)

    @classmethod
    def build(cls, data: RecoveryData, radius: int) -> NeighbourPool:
        nb = data.neighbours[data.neighbours["signed_distance"].abs() <= radius]
        col_of = {int(s): i for i, s in enumerate(data.segments_all)}
        groups = {int(k): g for k, g in nb.groupby("iu_ac")}
        m = 2 * radius
        cols = np.full((len(data.tcols), m), -1, dtype=np.int64)
        dist = np.zeros((len(data.tcols), m), dtype=np.int64)
        for j, s in enumerate(data.t_segments):
            g = groups.get(int(s))
            if g is None:
                continue
            g = g[g["neighbour_iu_ac"].isin(col_of)].sort_values("signed_distance")
            c = g["neighbour_iu_ac"].map(col_of).to_numpy(np.int64)[:m]
            cols[j, :len(c)] = c
            dist[j, :len(c)] = g["signed_distance"].to_numpy()[:m]
        return cls(cols, dist)


CALENDAR_FEATURE_CODES = {"day_type": ("day_type_code", 8), "vacation": ("vac_code", 2), "season": ("season_code", 4)}


def calendar_keys(data: RecoveryData, features: tuple[str, ...] | list[str] = ("day_type", "vacation", "season")
                  ) -> list[np.ndarray]:
    """Clés de ligne du profil calendaire, de la plus fine (toutes les variables) à la plus grossière (première
    variable seule), par retrait successif de la dernière variable. Valeur par défaut = clés de l'étude."""
    days = data.days
    dr = data.day_of_row
    h = data.hour
    out = []
    for n in range(len(features), 0, -1):
        code = np.zeros(len(dr), dtype=np.int64)
        for f in features[:n]:
            col, card = CALENDAR_FEATURE_CODES[f]
            code = code * card + days[col].to_numpy()[dr]
        out.append(code * 24 + h)
    return out


class HourlyContext:
    """Paramètres d'un lot : ajustés sur les lignes d'ajustement du tableau masqué."""

    def __init__(self, data: RecoveryData, cfg: RecoveryConfig, km: np.ndarray, pool: NeighbourPool,
                 cal_keys: list[np.ndarray]) -> None:
        self.d, self.cfg, self.km, self.pool, self.cal_keys = data, cfg, km, pool, cal_keys
        fit = data.fit_rows
        self.profile = fit_profile(km, data.slots, fit)                   # (S_all, 168)
        self.resid_fit = km[fit] - self.profile[:, data.slots[fit]].T
        self._fit_calendar(fit)
        self._fit_correlations(fit)
        self.spatial: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._fit_spatial()

    # ------------------------------------------------------------------ profils
    def prof168(self, rows: np.ndarray, cols_all: np.ndarray) -> np.ndarray:
        return self.profile[cols_all, self.d.slots[rows]]

    def resid(self, rows: np.ndarray, cols_all: np.ndarray) -> np.ndarray:
        return self.km[rows, cols_all] - self.prof168(rows, cols_all)

    def _fit_calendar(self, fit: np.ndarray) -> None:
        kt = self.km[fit][:, self.d.tcols]
        n_s = kt.shape[1]
        fin = np.isfinite(kt)
        self.cal_tables = []
        for key in self.cal_keys:
            k_fit = key[fit]
            n_keys = int(key.max()) + 1
            idx = (k_fit[:, None] * n_s + np.arange(n_s)[None, :])[fin]
            s = np.bincount(idx, weights=kt[fin], minlength=n_keys * n_s).reshape(n_keys, n_s)
            c = np.bincount(idx, minlength=n_keys * n_s).reshape(n_keys, n_s)
            with np.errstate(invalid="ignore", divide="ignore"):
                self.cal_tables.append(np.where(c >= self.cfg.profile_min_count, s / np.maximum(c, 1), np.nan))

    def prof_cal(self, rows: np.ndarray, cols_t: np.ndarray) -> np.ndarray:
        out = np.full(len(rows), np.nan)
        for key, table in zip(self.cal_keys, self.cal_tables):
            todo = ~np.isfinite(out)
            if not todo.any():
                break
            out[todo] = table[key[rows[todo]], cols_t[todo]]
        return out

    # ------------------------------------------------------------------ voisinage
    def _fit_correlations(self, fit: np.ndarray) -> None:
        km_fit = self.km[fit]
        n_t, m = self.pool.cols.shape
        self.corr_raw = np.full((n_t, m), np.nan)
        self.corr_res = np.full((n_t, m), np.nan)
        for j in range(n_t):
            ok = self.pool.cols[j] >= 0
            if not ok.any():
                continue
            nbc = self.pool.cols[j, ok]
            c = self.d.tcols[j]
            a = np.repeat(km_fit[:, [c]], len(nbc), axis=1)
            self.corr_raw[j, ok], _ = pearson_columnwise(a, km_fit[:, nbc], self.cfg.min_fit_points)
            ar = np.repeat(self.resid_fit[:, [c]], len(nbc), axis=1)
            self.corr_res[j, ok], _ = pearson_columnwise(ar, self.resid_fit[:, nbc], self.cfg.min_fit_points)

    def _weights(self, depth: int | None, weighting: str, topk: int | None) -> np.ndarray:
        cols, dist = self.pool.cols, self.pool.dist
        valid = cols >= 0
        if topk is None:
            valid &= np.abs(dist) <= depth
        if weighting == "uniform":
            w = np.ones(cols.shape)
        elif weighting == "invdist":
            w = 1.0 / np.maximum(np.abs(dist), 1)
        elif weighting == "rawcorr":
            w = np.clip(np.nan_to_num(self.corr_raw, nan=0.0), 0, None)
        else:
            w = np.clip(np.nan_to_num(self.corr_res, nan=0.0), 0, None)
        w = np.where(valid, w, 0.0)
        if topk is not None:
            order = np.argsort(-w, axis=1)
            keep = np.zeros_like(valid)
            np.put_along_axis(keep, order[:, :topk], True, axis=1)
            w = np.where(keep, w, 0.0)
        return w

    def _fit_spatial(self) -> None:
        cfg = self.cfg
        specs = [(f"M2_d{D}_{wt}", D, wt, None) for D in cfg.spatial_depths for wt in cfg.spatial_weightings]
        specs += [(f"M2_topcorr{k}", None, "residcorr", k) for k in cfg.topcorr_ks]
        for name, D, wt, k in specs:
            w = self._weights(D, wt, k)
            beta = np.full(len(self.d.tcols), np.nan)
            for j, c in enumerate(self.d.tcols):
                sel = w[j] > 0
                if not sel.any():
                    continue
                x = _weighted_mean(self.resid_fit[:, self.pool.cols[j, sel]], w[j, sel])
                r = self.resid_fit[:, c]
                both = np.isfinite(x) & np.isfinite(r)
                den = float((x[both] ** 2).sum())
                if both.sum() >= cfg.min_fit_points and den > 0:
                    beta[j] = float((x[both] * r[both]).sum()) / den
            self.spatial[name] = (w, beta, np.array([D or 0, k or 0]))

    def spatial_estimate(self, name: str, rows: np.ndarray, cols_t: np.ndarray) -> np.ndarray:
        w, beta, _ = self.spatial[name]
        active = np.flatnonzero((w > 0).any(axis=0))          # positions de voisins utilisées par la variante
        nb_cols = self.pool.cols[cols_t][:, active]           # (n, M_actif)
        ww = w[cols_t][:, active]
        safe = np.where(nb_cols >= 0, nb_cols, 0)
        vals = self.km[rows[:, None], safe] - self.profile[safe, self.d.slots[rows][:, None]]
        ok = np.isfinite(vals) & (ww > 0)
        sw = np.where(ok, ww, 0.0).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            x = np.where(ok, vals * ww, 0.0).sum(axis=1) / sw
        x[sw <= 0] = np.nan
        c_all = self.d.tcols[cols_t]
        return self.prof168(rows, c_all) + beta[cols_t] * x

    # ------------------------------------------------------------------ estimations
    def estimate_all(self, rows: np.ndarray, cols_t: np.ndarray, limit_row: np.ndarray | None) -> dict[str, np.ndarray]:
        """Toutes les méthodes horaires aux cellules (rows, cols_t). `limit_row` : première ligne
        indisponible (cadre temps réel), None : cadre historique."""
        d = self.d
        c_all = d.tcols[cols_t]
        out: dict[str, np.ndarray] = {}
        self.timings: dict[str, float] = {}
        clock = time.perf_counter

        t0 = clock()
        prev, nxt = _prev_next(self.km, c_all, rows)
        if limit_row is not None:
            nxt = np.where(nxt >= limit_row, -1, nxt)
        both = (prev >= 0) & (nxt >= 0)
        p0, n0 = np.maximum(prev, 0), np.maximum(nxt, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = (rows - p0) / np.maximum(n0 - p0, 1)
        kp, kn = self.km[p0, c_all], self.km[n0, c_all]
        out["M1_lineaire"] = np.where(both, kp + frac * (kn - kp), np.nan)
        self.timings["M1_lineaire"] = clock() - t0
        t0 = clock()
        rp, rn = self.resid(p0, c_all), self.resid(n0, c_all)
        out["M1_profil_interp"] = np.where(both, self.prof168(rows, c_all) + rp + frac * (rn - rp), np.nan)
        self.timings["M1_profil_interp"] = clock() - t0 + self.timings["M1_lineaire"]
        for name in self.spatial:
            t0 = clock()
            out[name] = self.spatial_estimate(name, rows, cols_t)
            self.timings[name] = clock() - t0
        t0 = clock()
        out["M3_profil_hebdo"] = self.prof168(rows, c_all)
        self.timings["M3_profil_hebdo"] = clock() - t0
        t0 = clock()
        pc = self.prof_cal(rows, cols_t)
        out["M3_profil_cal"] = pc
        t_pc = clock() - t0
        self.timings["M3_profil_cal"] = t_pc
        for name, scope in (("M3_profil_cal_adj_jour", "day"), ("M3_profil_cal_adj_semaine", "week")):
            t0 = clock()
            out[name] = pc * self._level_ratio(rows, cols_t, scope)
            self.timings[name] = clock() - t0 + t_pc
        lo, hi = d.settings.quality.k_min, d.settings.quality.k_max
        return {k: np.clip(v, lo, hi) for k, v in out.items()}

    def _level_ratio(self, rows: np.ndarray, cols_t: np.ndarray, scope: str) -> np.ndarray:
        """Rapport observé / profil calendaire sur les heures observées (non masquées) du jour ou de la semaine,
        rétréci vers 1 : 1 + (rho - 1) n / (n + n0), borné."""
        d, cfg = self.d, self.cfg
        if scope == "day":
            unit = d.day_of_row[rows]
            start, end = d.day_bounds
            n0 = cfg.level_shrink_day_h
        else:
            unit = d.week_of_row[rows]
            start, end = d.week_bounds
            n0 = cfg.level_shrink_week_h
        pairs, inv = np.unique(np.column_stack([unit, cols_t]), axis=0, return_inverse=True)
        inv = inv.ravel()
        lens = end[pairs[:, 0]] - start[pairs[:, 0]]
        pid = np.repeat(np.arange(len(pairs)), lens)
        offs = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
        rr = start[pairs[:, 0]][pid] + offs
        jj = pairs[:, 1][pid]
        kv = self.km[rr, d.tcols[jj]]
        pv = self.prof_cal(rr, jj)
        ok = np.isfinite(kv) & np.isfinite(pv)
        so = np.bincount(pid, weights=np.where(ok, kv, 0.0), minlength=len(pairs))
        sp = np.bincount(pid, weights=np.where(ok, pv, 0.0), minlength=len(pairs))
        n = np.bincount(pid, weights=ok.astype(float), minlength=len(pairs))
        with np.errstate(invalid="ignore", divide="ignore"):
            rho = np.where(sp > 0, so / sp, 1.0)
        ratio = np.clip(1 + (rho - 1) * n / (n + n0), *cfg.level_ratio_bounds)
        return ratio[inv]


def _weighted_mean(vals: np.ndarray, w: np.ndarray) -> np.ndarray:
    ok = np.isfinite(vals)
    sw = (ok * w).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        x = np.where(ok, vals, 0.0) @ w / sw
    x[sw <= 0] = np.nan
    return x


def _prev_next(km: np.ndarray, cols_all: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dernière ligne valide < r et première ligne valide > r de la même colonne (-1 si aucune)."""
    prev = np.full(len(rows), -1, dtype=np.int64)
    nxt = np.full(len(rows), -1, dtype=np.int64)
    for c in np.unique(cols_all):
        sel = np.flatnonzero(cols_all == c)
        valid = np.flatnonzero(np.isfinite(km[:, c]))
        if not len(valid):
            continue
        r = rows[sel]
        pos_l = np.searchsorted(valid, r, side="left")
        pos_r = np.searchsorted(valid, r, side="right")
        prev[sel] = np.where(pos_l > 0, valid[np.maximum(pos_l - 1, 0)], -1)
        nxt[sel] = np.where(pos_r < len(valid), valid[np.minimum(pos_r, len(valid) - 1)], -1)
    return prev, nxt
