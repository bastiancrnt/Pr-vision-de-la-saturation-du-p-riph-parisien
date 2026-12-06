"""Évaluation journalière et horaire par tronçon (mailles fines) à partir des niveaux hebdomadaires enregistrés.

Pour chaque année, approche spatiale et groupe d'horizon (`annual` pour A, puis chaque horizon de
`weekly_forecast.evaluation.cell_horizons_weeks` pour B et C) : niveaux (unité × semaine) -> cellules
(heure × tronçon) par les facteurs de forme figés, bornage conservant la moyenne journalière, puis erreurs sur
un **ensemble commun de cellules observées** à toutes les prévisions comparées du groupe, toutes approches
confondues (même règle que la simulation). Oracles : `weekly_actual` (niveau hebdomadaire réel désagrégé :
erreur des seuls coefficients journaliers, parts spatiales et profils horaires) et `daily_actual` (niveau
journalier réel désagrégé : erreur des seuls profils horaires).

Sorties (cache Parquet, sommes additives pour regrouper les années sans biais) :
- `sums` : (année, groupe, maille, approche, stratégie, méthode, ventilation, modalité) -> n, Σe, Σ|e|, Σe² ;
  mailles `hour`, `day` (moyenne des heures communes d'un jour suffisamment couvert) et `segweek` (moyenne
  hebdomadaire d'un tronçon sur ses heures communes) ;
- `quant` : quantiles de l'erreur absolue et histogrammes de l'erreur ; `curves` : séries horaires moyennes
  par cercle (réel et prévision sur les mêmes cellules) pour les prévisions illustrées.
"""
from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd

from periph.run_analysis.context import Analysis
from periph.run_analysis.evaluation import WeeklyEval, read_forecasts

log = logging.getLogger(__name__)
CELLS_VERSION = "1"
EDGES = np.arange(-40, 40.01, 0.5)
PEAK_HOURS = ((7, 10), (16, 20))         # convention d'analyse : jours ouvrés, 7 h-10 h et 16 h-20 h (heure locale)
DOW = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]


def _grouped(codes: np.ndarray, n_codes: int, err: np.ndarray, name: str = "") -> tuple[np.ndarray, ...]:
    """Sommes par modalité ; un code négatif (modalité inconnue) est exclu et journalisé."""
    bad = codes < 0
    if bad.any():
        log.warning("Mailles fines : %d valeur(s) sans modalité pour la ventilation %s (exclues)", int(bad.sum()), name)
        codes, err = codes[~bad], err[~bad]
    n = np.bincount(codes, minlength=n_codes).astype("float64")
    return (n, np.bincount(codes, err, n_codes), np.bincount(codes, np.abs(err), n_codes),
            np.bincount(codes, err ** 2, n_codes))


def _frame(labels, sums, **meta) -> pd.DataFrame:
    n, se, sa, sq = sums
    keep = n > 0
    out = pd.DataFrame({"group": np.asarray(labels, dtype=object)[keep], "n": n[keep], "sum_err": se[keep],
                        "sum_abs": sa[keep], "sum_sq": sq[keep]})
    for k, v in meta.items():
        out[k] = v
    return out


class CellMetrics:
    def __init__(self, an: Analysis, ev: WeeklyEval, display: dict[str, list[str]]) -> None:
        self.an, self.ev = an, ev
        self.w = an.art.weekly
        self.display = display              # stratégie -> méthodes illustrées (courbes)
        self.dir = an.cache / "cells"
        self.horizons = [int(h) for h in self.w.evaluation.cell_horizons_weeks]
        self.sums = self.quant = self.curves = None

    # ------------------------------------------------------------------ construction
    def build(self, force: bool = False) -> None:
        sig = {"run_id": self.an.art.run_id, "version": CELLS_VERSION, "display": self.display,
               "horizons": self.horizons}
        sp = self.dir / "signature.json"
        if not force and sp.is_file() and json.loads(sp.read_text(encoding="utf-8")) == sig:
            self.load()
            log.info("Mailles fines : cache réutilisé (%s)", self.dir)
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        sums, quant, curves = [], [], []
        for year in self.ev.years:
            s, q, c = self._year(year)
            sums += s
            quant += q
            curves += c
        self.sums = pd.concat(sums, ignore_index=True)
        self.quant = pd.DataFrame(quant)
        self.curves = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
        self.sums.to_parquet(self.dir / "sums.parquet", index=False)
        self.quant.to_parquet(self.dir / "quant.parquet", index=False)
        self.curves.to_parquet(self.dir / "curves.parquet", index=False)
        sp.write_text(json.dumps(sig), encoding="utf-8")

    def load(self) -> None:
        self.sums = pd.read_parquet(self.dir / "sums.parquet")
        self.quant = pd.read_parquet(self.dir / "quant.parquet")
        self.curves = pd.read_parquet(self.dir / "curves.parquet")

    # ------------------------------------------------------------------ une année
    def _levels(self, year: int, approach: str, ys) -> dict[tuple, np.ndarray]:
        """Niveaux (U, W) dans l'ordre de la forme : A (version unique), B et C par horizon, oracle hebdomadaire."""
        units = ys.unit_ids
        weeks = pd.DatetimeIndex(ys.weeks["week_start"])
        t = self.ev.targets
        t = t[(t["approach"] == approach) & (t["target_iso_year"] == year)]
        def mat(frame: pd.DataFrame, col: str) -> np.ndarray:
            pv = frame.pivot_table(index="unit_id", columns="target_start", values=col, aggfunc="first")
            return pv.reindex(index=units, columns=weeks).to_numpy("float64")
        out: dict[tuple, np.ndarray] = {}
        for m in self.ev.a_methods:
            if f"levelA_{m}" in t:
                out[("annual", "A", m)] = mat(t, f"levelA_{m}")
        oracle = t.assign(o=np.where(t["pair_ok"], t["actual"] / t["factor"], np.nan))
        out[("oracle", "oracle", "weekly_actual")] = mat(oracle, "o")
        for s in ("B", "C"):
            f = read_forecasts(self.an.art.run_dir, s, approach, ["method", "unit_id", "target_start",
                                                                 "horizon_weeks", "value"], years=[year])
            f = f[f["horizon_weeks"].isin(self.horizons)]
            for (h, m), g in f.groupby(["horizon_weeks", "method"]):
                out[(str(int(h)), s, m)] = mat(g, "value")
        return out

    def _year(self, year: int):
        from periph.disaggregation.reconciliation import clip_preserving_mean
        from periph.evaluation.metrics import congestion_class
        from periph.evaluation.weekly import daily_oracle_cells
        sh = self.an.shapes
        k = sh.k_obs(year)
        days = sh.days(year)
        hour = sh.hour_of_row(year)
        ev_cfg = self.an.art.settings.evaluation
        shapes = {a: sh.get(year, a) for a in self.ev.approaches}
        levels = {a: self._levels(year, a, shapes[a]) for a in self.ev.approaches}
        sh0 = shapes[self.ev.approaches[0]].shape
        day_of_row, week_of_row, ds = sh0.day_of_row, sh0.week_of_row, sh0.day_starts
        n_hours = sh0.n_hours
        segs = self.an.shapes.cells.segments.astype(str)
        dirs = sh0.directions.astype(str)
        dow = days["dow"].to_numpy().astype(np.int64)
        is_hol = days["is_holiday"].to_numpy(bool)
        is_bridge = days["is_bridge_day"].to_numpy(bool)
        is_vac = days["is_vacation_day"].to_numpy(bool)
        month = days["month"].to_numpy()
        vac_cat = days["vacation_week_category"].astype(str).to_numpy()
        day_type = np.where(is_hol, "férié", np.asarray(DOW)[dow])
        week_starts = np.flatnonzero(np.r_[True, week_of_row[1:] != week_of_row[:-1]])
        n_weeks = len(week_starts)
        week_hours = np.diff(np.r_[week_starts, len(week_of_row)]).astype("float64")
        bounds = sh.bounds
        groups = ["annual"] + [str(h) for h in self.horizons]
        sums, quant, curves = [], [], []
        disp = {(s, m) for s, ms in self.display.items() for m in ms} | {("oracle", "weekly_actual"),
                                                                         ("oracle", "daily_actual")}
        for g in groups:
            keys = {a: {kk: v for kk, v in levels[a].items() if kk[0] in (g, "oracle") or (kk[1] == "A")}
                    for a in self.ev.approaches}
            common = np.isfinite(k)
            for a, d in keys.items():
                shp = shapes[a].shape
                for lv in d.values():
                    common &= np.isfinite(lv[shp.unit_of_segment][:, week_of_row].T * shp.cell_shape)
            rr, cc = np.nonzero(common)
            if not len(rr):
                continue
            kk_ = k[rr, cc]
            dr = day_of_row[rr]
            peak = np.zeros(len(rr), bool)
            for lo, hi in PEAK_HOURS:
                peak |= (hour[rr] >= lo) & (hour[rr] < hi)
            peak &= (dow[dr] < 5) & ~is_hol[dr]
            cong = np.asarray(congestion_class(kk_, ev_cfg.congestion_bins, ev_cfg.congestion_labels).codes)
            hourly_codes = {
                "overall": (np.zeros(len(rr), int), ["all"]),
                "hour": (hour[rr].astype(int), [str(i) for i in range(24)]),
                "dow": (dow[dr], DOW), "day_type": pd.factorize(day_type[dr], sort=True),
                "month": (month[dr] - 1, [str(i) for i in range(1, 13)]),
                "segment": (cc, list(segs)), "direction": pd.factorize(dirs[cc], sort=True),
                "vacation_week_category": pd.factorize(vac_cat[dr], sort=True),
                "holiday": (is_hol[dr].astype(int), ["non férié", "férié"]),
                "bridge": (is_bridge[dr].astype(int), ["hors pont", "pont"]),
                "vacation_day": (is_vac[dr].astype(int), ["hors vacances", "vacances"]),
                "peak": (peak.astype(int), ["creuse", "pointe"]),
                "week": (week_of_row[rr], [str(i + 1) for i in range(n_weeks)]),
                "dow_hour": (dow[dr] * 24 + hour[rr].astype(int), [f"{d}|{h}" for d in range(7) for h in range(24)]),
            }
            hourly_codes = {n: (np.asarray(c), list(l)) for n, (c, l) in hourly_codes.items()}
            okc = cong >= 0
            # Journalier : heures communes d'un (jour, tronçon) suffisamment couvert.
            n_d = np.add.reduceat(common.astype("float64"), ds, axis=0)
            a_d = np.add.reduceat(np.where(common, k, 0.0), ds, axis=0)
            ok_d = n_d >= self.w.coverage.min_day_coverage * n_hours[:, None]
            di, dj = np.nonzero(ok_d)
            act_d = a_d[di, dj] / n_d[di, dj]
            cong_d = np.asarray(congestion_class(act_d, ev_cfg.congestion_bins, ev_cfg.congestion_labels).codes)
            daily_codes = {
                "overall": (np.zeros(len(di), int), ["all"]), "dow": (dow[di], DOW),
                "day_type": pd.factorize(day_type[di], sort=True), "month": (month[di] - 1, [str(i) for i in range(1, 13)]),
                "segment": (dj, list(segs)), "direction": pd.factorize(dirs[dj], sort=True),
                "vacation_week_category": pd.factorize(vac_cat[di], sort=True),
                "holiday": (is_hol[di].astype(int), ["non férié", "férié"]),
                "bridge": (is_bridge[di].astype(int), ["hors pont", "pont"]),
                "vacation_day": (is_vac[di].astype(int), ["hors vacances", "vacances"]),
                "week": (sh0.week_of_day[di], [str(i + 1) for i in range(n_weeks)]),
            }
            daily_codes = {n: (np.asarray(c), list(l)) for n, (c, l) in daily_codes.items()}
            # Hebdomadaire par tronçon : heures communes de la semaine (couverture >= min_pair_coverage).
            n_w = np.add.reduceat(common.astype("float64"), week_starts, axis=0)
            a_w = np.add.reduceat(np.where(common, k, 0.0), week_starts, axis=0)
            ok_w = n_w >= self.w.coverage.min_pair_coverage * week_hours[:, None]
            wi, wj = np.nonzero(ok_w)
            sw_codes = {"overall": (np.zeros(len(wi), int), ["all"]), "segment": (wj, list(segs)),
                        "direction": pd.factorize(dirs[wj], sort=True), "week": (wi, [str(i + 1) for i in range(n_weeks)])}
            sw_codes = {n: (np.asarray(c), list(l)) for n, (c, l) in sw_codes.items()}
            for a, d in keys.items():
                shp = shapes[a].shape
                items = list(d.items()) + [(("oracle", "oracle", "daily_actual"), None)]
                for (grp, strategy, method), lv in items:
                    if lv is None:
                        cells = daily_oracle_cells(SimpleNamespace(shape=shp), k)
                        if bounds is not None:
                            cells, _ = clip_preserving_mean(cells, ds, *bounds)
                    else:
                        cells, _ = shp.cells(lv, bounds)
                    meta = dict(target_iso_year=year, horizon_group=g, approach=a, strategy=strategy, method=method)
                    err = cells[rr, cc] - kk_
                    for name, (codes, labels) in hourly_codes.items():
                        sums.append(_frame(labels, _grouped(codes, len(labels), err, name), granularity="hour",
                                           breakdown=name, **meta))
                    sums.append(_frame(ev_cfg.congestion_labels, _grouped(cong[okc], len(ev_cfg.congestion_labels),
                                                                         err[okc]), granularity="hour",
                                       breakdown="congestion_class", **meta))
                    quant.append({**meta, "granularity": "hour", **_quant(err)})
                    f_d = np.add.reduceat(np.where(common, cells, 0.0), ds, axis=0)
                    derr = (f_d[di, dj] - a_d[di, dj]) / n_d[di, dj]
                    for name, (codes, labels) in daily_codes.items():
                        sums.append(_frame(labels, _grouped(codes, len(labels), derr, name), granularity="day",
                                           breakdown=name, **meta))
                    okd = cong_d >= 0
                    sums.append(_frame(ev_cfg.congestion_labels, _grouped(cong_d[okd], len(ev_cfg.congestion_labels),
                                                                         derr[okd]), granularity="day",
                                       breakdown="congestion_class", **meta))
                    quant.append({**meta, "granularity": "day", **_quant(derr)})
                    f_w = np.add.reduceat(np.where(common, cells, 0.0), week_starts, axis=0)
                    werr = (f_w[wi, wj] - a_w[wi, wj]) / n_w[wi, wj]
                    for name, (codes, labels) in sw_codes.items():
                        sums.append(_frame(labels, _grouped(codes, len(labels), werr, name), granularity="segweek",
                                           breakdown=name, **meta))
                    quant.append({**meta, "granularity": "segweek", **_quant(werr)})
                    # Courbes : A et oracles dans le groupe « annual », B et C au plus petit horizon évalué.
                    want = "annual" if strategy in ("A", "oracle") else str(min(self.horizons))
                    if (strategy, method) in disp and g == want:
                        curves.append(_curves(cells, k, common, dirs, day_of_row, hour, meta))
            log.info("Mailles fines : %d, groupe %s (%d cellules communes)", year, g, len(rr))
        return sums, quant, curves


def _quant(err: np.ndarray) -> dict:
    a = np.abs(err)
    if not len(a):
        return {"n": 0}
    h = np.histogram(np.clip(err, EDGES[0], EDGES[-1] - 1e-9), bins=EDGES)[0]
    return {"n": len(a), "mae": a.mean(), "bias": err.mean(), "std": err.std(), "median_ae": float(np.median(a)),
            "p90_ae": float(np.quantile(a, 0.9)), "p95_ae": float(np.quantile(a, 0.95)),
            "hist": h.astype(np.int64).tolist()}


def _curves(cells, k, common, dirs, day_of_row, hour, meta) -> pd.DataFrame:
    """Moyennes horaires par cercle (sens) sur les cellules communes : réel et prévision."""
    frames = []
    for d in sorted(set(dirs)):
        cols = dirs == d
        c = common[:, cols]
        n = c.sum(axis=1).astype("float64")
        with np.errstate(invalid="ignore", divide="ignore"):
            fc = np.where(c, cells[:, cols], 0.0).sum(axis=1) / n
            ac = np.where(c, k[:, cols], 0.0).sum(axis=1) / n
        frames.append(pd.DataFrame({"row": np.arange(len(n)), "day": day_of_row, "hour": hour, "direction": d,
                                    "n": n, "forecast": fc, "actual": ac}))
    return pd.concat(frames, ignore_index=True).assign(**meta)


def pooled(sums: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Métriques regroupées à partir des sommes (années, modalités) : n, MAE, RMSE, biais."""
    g = sums.groupby(by, observed=True, dropna=False)[["n", "sum_err", "sum_abs", "sum_sq"]].sum().reset_index()
    g["mae"] = g["sum_abs"] / g["n"]
    g["rmse"] = np.sqrt(g["sum_sq"] / g["n"])
    g["bias"] = g["sum_err"] / g["n"]
    return g.drop(columns=["sum_err", "sum_abs", "sum_sq"])
