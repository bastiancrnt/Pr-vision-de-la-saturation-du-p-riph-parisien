"""Scénarios de masquage artificiel (section 7) et constitution des lots.

Principes :
- seules des cellules RÉELLEMENT observées sont masquées ; la vérité terrain d'une unité-semaine est sa
  moyenne avant masquage, calculée sur ses cellules observées ;
- un lot = un scénario ; au plus un cas par (semaine, cercle) dans un lot : deux cas ne se perturbent
  jamais (ni la vérité, ni le voisinage spatial du même cercle à la même heure) ;
- toutes les méthodes sont appliquées au MÊME lot (mêmes masques) ;
- les cas de développement (2020-2023) et hors échantillon (2024-2025) sont tirés séparément ; les motifs
  réalistes sont extraits de la même période que le cas qui les reçoit ;
- graine configurable : tirages reproductibles (un générateur dérivé par scénario).
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from periph.recovery.config import RecoveryConfig
from periph.recovery.data import RecoveryData


@dataclass(frozen=True)
class Scenario:
    name: str
    family: str
    kind: str
    params: dict = field(default_factory=dict)


@dataclass
class Batch:
    scenario: Scenario
    cases: pd.DataFrame          # une ligne par cas (case_idx = position)
    rows: np.ndarray             # cellules masquées : ligne
    cols_all: np.ndarray         # cellules masquées : colonne dans k_all
    case_of_cell: np.ndarray
    seg_targets: pd.DataFrame    # (case_idx, col_t) tronçons-semaines évalués
    ring_targets: pd.DataFrame   # (case_idx, direction) cercles-semaines évalués


def scenario_list(cfg: RecoveryConfig, families: set[str] | None = None) -> list[Scenario]:
    out = [Scenario(f"isolee_{L}h", "isolee", "block", {"length": L}) for L in cfg.isolated_lengths_h]
    out += [Scenario(f"dispersee_{n}h", "dispersee", "dispersed", {"hours": n}) for n in cfg.dispersed_hours]
    out.append(Scenario(f"par_jour_{cfg.per_day_hours[0]}a{cfg.per_day_hours[1]}h", "dispersee", "per_day", {}))
    out += [Scenario("jour_1", "longue", "days", {"n": 1, "consecutive": True}),
            Scenario("jours_2_non_consecutifs", "longue", "days", {"n": 2, "consecutive": False}),
            Scenario("jours_2_consecutifs", "longue", "days", {"n": 2, "consecutive": True}),
            Scenario("jours_3_consecutifs", "longue", "days", {"n": 3, "consecutive": True})]
    for L in cfg.spatial_block_hours:
        for layout in ("single", "neighbours", "distant", "ring_major", "ring_full", "both_rings"):
            out.append(Scenario(f"spatiale_{layout}_{L}h", "spatiale", "spatial", {"layout": layout, "length": L}))
    out += [Scenario("realiste_troncon", "realiste", "pattern_segment", {}),
            Scenario("realiste_cercle", "realiste", "pattern_ring", {})]
    return [s for s in out if families is None or s.family in families]


class Eligibility:
    """Unités-semaines suffisamment complètes pour servir de vérité terrain, et motifs réels."""

    def __init__(self, data: RecoveryData, cfg: RecoveryConfig) -> None:
        w_start, _ = data.week_bounds
        expected = data.weeks["n_hours_expected"].to_numpy("float64")
        obs = np.isfinite(data.k_t)
        n_obs = np.add.reduceat(obs.astype(np.int32), w_start, axis=0)
        self.seg_cov = n_obs / expected[:, None]
        self.ring_cov = np.column_stack([n_obs[:, data.ring_t_cols[d]].sum(axis=1) / (expected * len(data.ring_t_cols[d]))
                                         for d in data.directions])
        ok_week = ~data.weeks["truncated"].to_numpy()
        iso = data.weeks["iso_year"].to_numpy()
        self.period = np.where(np.isin(iso, cfg.dev_years), "dev", np.where(np.isin(iso, cfg.oos_years), "oos", ""))
        self.seg_ok = (self.seg_cov >= cfg.truth_min_segment_coverage) & ok_week[:, None] & (self.period != "")[:, None]
        self.ring_ok = (self.ring_cov >= cfg.truth_min_ring_coverage) & ok_week[:, None] & (self.period != "")[:, None]
        lo, hi = cfg.pattern_coverage_range
        self.seg_pattern = (self.seg_cov >= lo) & (self.seg_cov < hi) & ok_week[:, None]
        self.ring_pattern = (self.ring_cov >= lo) & (self.ring_cov < hi) & ok_week[:, None]


def _rng(cfg: RecoveryConfig, name: str, salt: str = "") -> np.random.Generator:
    return np.random.default_rng([cfg.seed, zlib.crc32(f"{name}|{salt}".encode())])


class BatchBuilder:
    def __init__(self, data: RecoveryData, cfg: RecoveryConfig, elig: Eligibility) -> None:
        self.d, self.cfg, self.e = data, cfg, elig
        self.w_start, self.w_end = data.week_bounds
        self.dir_index = {d: i for i, d in enumerate(data.directions)}

    # ------------------------------------------------------------------ placement temporel
    def _day_rows(self, w: int) -> list[np.ndarray]:
        r = np.arange(self.w_start[w], self.w_end[w])
        days = self.d.day_of_row[r]
        return [r[days == u] for u in np.unique(days)]

    def _block(self, w: int, length: int, i: int, rng: np.random.Generator) -> np.ndarray:
        """Bloc contigu ; contexte stratifié : (ouvré / week-end) x (pointe / creuse) selon le rang du cas."""
        days = self._day_rows(w)
        weekend = (i // 2) % 2 == 1
        peak = i % 2 == 0
        cand = [r for r in days if (self.d.dow[r[0]] >= 5) == weekend] or days
        day = cand[rng.integers(len(cand))]
        hours = self.d.hour[day]
        sel = np.isin(hours, self.cfg.peak_hours) if peak else ~np.isin(hours, self.cfg.peak_hours)
        start = int(rng.choice(day[sel] if sel.any() else day))
        start = min(start, self.w_end[w] - length)
        return np.arange(max(start, self.w_start[w]), max(start, self.w_start[w]) + length)

    def _runs(self, rows: np.ndarray, total: int, max_run: int, rng: np.random.Generator) -> np.ndarray:
        """`total` heures en courtes suites (1..max_run) non adjacentes tirées dans `rows`."""
        taken = np.zeros(len(rows), bool)
        out = 0
        for p in rng.permutation(len(rows)):
            if out >= total:
                break
            L = int(min(rng.integers(1, max_run + 1), total - out))
            lo, hi = max(p - 1, 0), min(p + L + 1, len(rows))
            if p + L > len(rows) or taken[lo:hi].any():
                continue
            taken[p:p + L] = True
            out += L
        return rows[taken]

    def _segment_rows(self, sc: Scenario, w: int, i: int, rng: np.random.Generator) -> np.ndarray:
        if sc.kind == "block":
            return self._block(w, sc.params["length"], i, rng)
        rows = np.arange(self.w_start[w], self.w_end[w])
        if sc.kind == "dispersed":
            return self._runs(rows, sc.params["hours"], self.cfg.dispersed_max_run_h, rng)
        if sc.kind == "per_day":
            lo, hi = self.cfg.per_day_hours
            return np.concatenate([self._runs(r, int(rng.integers(lo, hi + 1)), 2, rng) for r in self._day_rows(w)])
        if sc.kind == "days":
            days = self._day_rows(w)
            n = sc.params["n"]
            if sc.params["consecutive"]:
                s = int(rng.integers(0, len(days) - n + 1))
                pick = list(range(s, s + n))
            else:
                while True:
                    pick = sorted(rng.choice(len(days), n, replace=False).tolist())
                    if all(b - a >= 2 for a, b in zip(pick, pick[1:])):
                        break
            return np.concatenate([days[p] for p in pick])
        raise ValueError(sc.kind)

    # ------------------------------------------------------------------ sélection des unités
    def _draw_units(self, ok: np.ndarray, n_dev: int, n_oos: int, rng: np.random.Generator) -> list[tuple[int, int]]:
        """(semaine, colonne) éligibles, au plus une par (semaine, cercle) ; `ok` : (W, C)."""
        out = []
        for period, n in (("dev", n_dev), ("oos", n_oos)):
            w_idx, c_idx = np.nonzero(ok & (self.e.period == period)[:, None])
            used: set[int] = set()
            got = 0
            for p in rng.permutation(len(w_idx)):
                if got >= n:
                    break
                if int(w_idx[p]) in used:
                    continue
                used.add(int(w_idx[p]))
                out.append((int(w_idx[p]), int(c_idx[p])))
                got += 1
        return out

    def build(self, sc: Scenario, n_cases: int, oos_share: float, salt: str = "") -> Batch:
        cfg, d, e = self.cfg, self.d, self.e
        rng = _rng(cfg, sc.name, cfg.mode + salt)
        n_oos = int(round(n_cases * oos_share))
        n_dev = n_cases - n_oos
        cases, cells_r, cells_c, cells_k, seg_t, ring_t = [], [], [], [], [], []

        def add(w: int, dirs: list[str], rows: np.ndarray, cols_all: np.ndarray, extra: dict) -> None:
            rr = np.repeat(rows, len(cols_all))
            cc = np.tile(cols_all, len(rows))
            keep = np.isfinite(d.k_all[rr, cc])
            rr, cc = rr[keep], cc[keep]
            tmask = d.all_to_t[cc] >= 0
            if not tmask.any():
                return
            idx = len(cases)
            cases.append({"week_index": w, "direction": "+".join(dirs), "period": e.period[w],
                          "iso_year": int(d.weeks["iso_year"].iat[w]), **extra})
            cells_r.append(rr)
            cells_c.append(cc)
            cells_k.append(np.full(len(rr), idx))
            for j in np.unique(d.all_to_t[cc[tmask]]):
                if e.seg_ok[w, j]:
                    seg_t.append((idx, int(j)))
            for dd in dirs:
                if e.ring_ok[w, self.dir_index[dd]]:
                    ring_t.append((idx, dd))

        if sc.kind in ("block", "dispersed", "per_day", "days"):
            seg_units = self._draw_units_by_ring(e.seg_ok, n_dev, n_oos, rng)
            for i, (w, j) in enumerate(seg_units):
                rows = self._segment_rows(sc, w, i, rng)
                add(w, [d.t_direction[j]], rows, np.array([d.tcols[j]]), {"n_rows_masked": len(rows)})
        elif sc.kind == "spatial":
            layout, L = sc.params["layout"], sc.params["length"]
            if layout in ("single", "neighbours", "distant"):
                units = self._draw_units_by_ring(e.seg_ok, n_dev, n_oos, rng)
            elif layout == "both_rings":
                units = [(w, 0) for w, _ in self._draw_units(e.ring_ok.all(axis=1, keepdims=True), n_dev, n_oos, rng)]
            else:
                units = [(w, c) for w, c in self._draw_units(e.ring_ok, n_dev, n_oos, rng)]
            for i, (w, c) in enumerate(units):
                rows = self._day_rows(w)[int(rng.integers(len(self._day_rows(w))))] if L >= 24 else \
                    self._block(w, L, i, rng)
                cols, dirs = self._spatial_columns(layout, w, c, rng)
                add(w, dirs, rows, cols, {"layout": layout, "n_rows_masked": len(rows), "n_cols_masked": len(cols)})
        elif sc.kind == "pattern_segment":
            for w, j in self._draw_units_by_ring(e.seg_ok, n_dev, n_oos, rng):
                src = self._pattern_source(e.seg_pattern, e.period[w], rng)
                if src is None:
                    continue
                ws, js = src
                rows = self._pattern_rows(ws, d.tcols[js], w)
                add(w, [d.t_direction[j]], rows, np.array([d.tcols[j]]),
                    {"pattern_week": ws, "pattern_iu_ac": int(d.t_segments[js]),
                     "pattern_coverage": float(e.seg_cov[ws, js])})
        elif sc.kind == "pattern_ring":
            for w, c in self._draw_units(e.ring_ok, n_dev, n_oos, rng):
                dd = d.directions[c]
                src = self._pattern_source(e.ring_pattern[:, [c]], e.period[w], rng)
                if src is None:
                    continue
                ws = src[0]
                ring_cols = d.ring_all_cols[dd]
                miss = ~np.isfinite(d.k_all[self.w_start[ws]:self.w_end[ws]][:, ring_cols])
                n = min(miss.shape[0], self.w_end[w] - self.w_start[w])
                r_off, c_off = np.nonzero(miss[:n])
                rr = self.w_start[w] + r_off
                cc = ring_cols[c_off]
                keep = np.isfinite(d.k_all[rr, cc])
                idx_before = len(cases)
                add_cells = (rr[keep], cc[keep])
                # ajout direct (motif non rectangulaire)
                if not keep.any():
                    continue
                cases.append({"week_index": w, "direction": dd, "period": e.period[w],
                              "iso_year": int(d.weeks["iso_year"].iat[w]), "pattern_week": ws,
                              "pattern_coverage": float(e.ring_cov[ws, c])})
                cells_r.append(add_cells[0])
                cells_c.append(add_cells[1])
                cells_k.append(np.full(keep.sum(), idx_before))
                tj = d.all_to_t[add_cells[1]]
                for j in np.unique(tj[tj >= 0]):
                    if e.seg_ok[w, j]:
                        seg_t.append((idx_before, int(j)))
                if e.ring_ok[w, c]:
                    ring_t.append((idx_before, dd))
        else:
            raise ValueError(sc.kind)

        cases_df = pd.DataFrame(cases)
        if len(cases_df):
            cases_df.insert(0, "case_id", [f"{sc.name}#{i}" for i in range(len(cases_df))])
            cases_df["scenario"] = sc.name
            cases_df["family"] = sc.family
        cat = (lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.array([], dtype=dt))
        return Batch(sc, cases_df, cat(cells_r, np.int64), cat(cells_c, np.int64), cat(cells_k, np.int64),
                     pd.DataFrame(seg_t, columns=["case_idx", "col_t"]),
                     pd.DataFrame(ring_t, columns=["case_idx", "direction"]))

    def _draw_units_by_ring(self, seg_ok: np.ndarray, n_dev: int, n_oos: int,
                            rng: np.random.Generator) -> list[tuple[int, int]]:
        """Tronçons-semaines éligibles, au plus un par (semaine, cercle)."""
        out = []
        for period, n in (("dev", n_dev), ("oos", n_oos)):
            w_idx, j_idx = np.nonzero(seg_ok & (self.e.period == period)[:, None])
            used: set[tuple[int, str]] = set()
            for p in rng.permutation(len(w_idx)):
                if len([u for u in out if self.e.period[u[0]] == period]) >= n:
                    break
                key = (int(w_idx[p]), str(self.d.t_direction[j_idx[p]]))
                if key in used:
                    continue
                used.add(key)
                out.append((int(w_idx[p]), int(j_idx[p])))
        return out

    def _spatial_columns(self, layout: str, w: int, c: int, rng: np.random.Generator) -> tuple[np.ndarray, list[str]]:
        d, g = self.d, self.cfg.spatial_group_size
        if layout == "both_rings":
            return np.concatenate([d.ring_all_cols[x] for x in d.directions]), list(d.directions)
        if layout in ("single", "neighbours", "distant"):
            dd = str(d.t_direction[c])
            ring = d.ring_all_cols[dd]
            p = int(np.flatnonzero(ring == d.tcols[c])[0])
            n = len(ring)
            if layout == "single":
                return np.array([ring[p]]), [dd]
            if layout == "neighbours":
                off = int(rng.integers(0, g))
                return ring[(p - off + np.arange(g)) % n], [dd]
            return ring[(p + np.arange(g) * (n // g)) % n], [dd]
        dd = d.directions[c]
        ring = d.ring_all_cols[dd]
        n = len(ring)
        if layout == "ring_full":
            return ring, [dd]
        m = max(1, int(round(self.cfg.ring_major_share * n)))
        return ring[(int(rng.integers(n)) + np.arange(m)) % n], [dd]

    def _pattern_source(self, pattern_ok: np.ndarray, period: str, rng: np.random.Generator):
        w_idx, c_idx = np.nonzero(pattern_ok & (self.e.period == period)[:, None])
        if not len(w_idx):
            return None
        p = int(rng.integers(len(w_idx)))
        return int(w_idx[p]), int(c_idx[p])

    def _pattern_rows(self, ws: int, col_all: int, w: int) -> np.ndarray:
        miss = ~np.isfinite(self.d.k_all[self.w_start[ws]:self.w_end[ws], col_all])
        n = min(len(miss), self.w_end[w] - self.w_start[w])
        return self.w_start[w] + np.flatnonzero(miss[:n])
