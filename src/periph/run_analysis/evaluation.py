"""Tables d'évaluation hebdomadaire partagées (calculées une fois, mises en cache Parquet).

- `targets` : une ligne par (approche, unité, semaine cible) des années de validation : réel observé
  (`k_mean_observed`, jamais de valeur reconstruite), facteur d'appariement, couverture, `pair_ok` (semaine
  comparable, critère D22), contexte calendaire et qualité, prévisions A de chaque méthode (`predA_<méthode>`) ;
- `eval_<approche>_<stratégie>` (B, C) : une ligne par prévision émise sur une semaine comparable : méthode,
  horizon, émission, prévision comparable `pred` = niveau × facteur, erreur `err`, appartenance au périmètre
  commun B/C (`in_common`, mêmes règles que la simulation).

Facteur d'appariement (prévision comparable aux seules cellules observées, D22) : lu dans
`weekly/<année>/<approche>/actuals.csv` s'il a été enregistré, sinon recalculé à partir des facteurs de forme
reconstruits (`shapes.py`) ; à défaut, facteur 1 (comparaison non appariée, signalée).
La prévision A d'une cible est unique (émission initiale) : elle est identique quelle que soit la date
d'émission de B ou C à laquelle on la compare (vérifié : `a_versions_max`).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from periph.run_analysis.context import Analysis

log = logging.getLogger(__name__)
EVAL_VERSION = "1"
FORECAST_COLUMNS = ["strategy", "method", "approach", "unit_id", "target_start", "horizon_weeks", "issue_sequence",
                    "issue_time_local", "value", "n_comparison_weeks"]


def forecast_files(run_dir: Path, strategy: str, approach: str) -> list[Path]:
    return sorted((run_dir / "forecasts" / f"strategy={strategy}" / approach).glob("*.parquet"))


def read_forecasts(run_dir: Path, strategy: str, approach: str, columns: list[str] | None = None,
                   years: list[int] | None = None) -> pd.DataFrame:
    """Lecture sélective (colonnes, années cibles) des versions d'une stratégie et d'une approche."""
    cols = columns or FORECAST_COLUMNS
    frames = []
    for p in forecast_files(run_dir, strategy, approach):
        if years is not None and not any(p.name.startswith(f"{y}-") for y in years):
            continue
        t = pq.read_table(p, columns=[c for c in cols if c in pq.read_schema(p).names])
        frames.append(t.to_pandas())
    if not frames:
        return pd.DataFrame(columns=cols)
    f = pd.concat(frames, ignore_index=True)
    for c in ("strategy", "method", "approach", "unit_id"):
        if c in f:
            f[c] = f[c].astype(str)
    return f


class WeeklyEval:
    """Accès aux tables d'évaluation hebdomadaire (construction ou cache)."""

    def __init__(self, an: Analysis) -> None:
        self.an = an
        self.art = an.art
        self.w = an.art.weekly
        self.dir = an.cache / "weekly"
        self.years = list(self.w.validation_years)
        self.approaches = list(self.w.spatial_approaches)
        self.ref = self.w.annual.reference_method
        self.base_b = self.w.correction.base_method
        self.a_methods = [m.name for m in self.w.annual.methods]
        self.factor_source = "?"
        self.checks: dict = {}
        self._targets: pd.DataFrame | None = None

    # ------------------------------------------------------------------ construction
    def build(self, force: bool = False) -> None:
        sig = {"run_id": self.art.run_id, "version": EVAL_VERSION,
               "files": sum(len(forecast_files(self.art.run_dir, s, a)) for s in "ABC" for a in self.approaches),
               "shapes": self.an.shapes is not None,
               "actuals": len(list((self.art.run_dir / "weekly").rglob("actuals.csv")))}
        sig_path = self.dir / "signature.json"
        if not force and sig_path.is_file() and json.loads(sig_path.read_text(encoding="utf-8")).get("sig") == sig:
            meta = json.loads(sig_path.read_text(encoding="utf-8"))
            self.factor_source, self.checks = meta["factor_source"], meta["checks"]
            log.info("Évaluation hebdomadaire : cache réutilisé (%s)", self.dir)
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        targets = self._build_targets()
        targets.to_parquet(self.dir / "targets.parquet", index=False)
        self._targets = targets
        for approach in self.approaches:
            t = targets[targets["approach"] == approach].reset_index(drop=True)
            frames = {}
            for strategy in ("B", "C"):
                frames[strategy] = self._build_eval(t, approach, strategy)
            self._common(targets, frames)
            for strategy, f in frames.items():
                f.to_parquet(self.dir / f"eval_{approach}_{strategy}.parquet", index=False)
            del frames
        sig_path.write_text(json.dumps({"sig": sig, "factor_source": self.factor_source, "checks": self.checks},
                                       default=str), encoding="utf-8")

    def _factor(self, year: int, approach: str, units: list[str], weeks: pd.DatetimeIndex) -> np.ndarray:
        saved = self.art.csv(f"weekly/{year}/{approach}/actuals.csv")
        if saved is not None and "matched_factor" in saved:
            self.factor_source = "enregistré par la simulation (actuals.csv)"
            saved["target_start"] = pd.to_datetime(saved["target_start"])
            pv = saved.astype({"unit_id": str}).pivot_table(index="unit_id", columns="target_start",
                                                            values="matched_factor")
            return pv.reindex(index=units, columns=weeks).to_numpy("float64")
        if self.an.shapes is not None:
            self.factor_source = "recalculé (facteurs de forme reconstruits)"
            ys = self.an.shapes.get(year, approach)
            f = self.an.shapes.matched_factor(year, approach)
            pos = {u: i for i, u in enumerate(ys.unit_ids)}
            wpos = {w: j for j, w in enumerate(pd.DatetimeIndex(ys.weeks["week_start"]))}
            out = np.full((len(units), len(weeks)), np.nan)
            for i, u in enumerate(units):
                for j, w in enumerate(weeks):
                    if u in pos and w in wpos:
                        out[i, j] = f[pos[u], wpos[w]]
            return out
        self.factor_source = "non disponible : facteur 1 (comparaison non appariée)"
        return np.ones((len(units), len(weeks)))

    def _build_targets(self) -> pd.DataFrame:
        art, w = self.art, self.w
        uw = art.p_parquet("weekly/units_weekly.parquet", columns=[
            "approach", "unit_id", "direction", "iso_year", "iso_week", "week_start", "k_mean_observed",
            "temporal_coverage", "cell_coverage", "n_cells_observed"])
        uw = uw[uw["iso_year"].isin(self.years) & uw["approach"].isin(self.approaches)]
        cal = art.p_parquet("weekly/calendar_weeks.parquet", columns=[
            "week_start", "month", "vacation_week_category", "n_holidays", "n_bridge_days", "n_vacation_days"])
        pol = art.parquet("weekly/coverage/unit_weeks_policy.parquet", columns=[
            "approach", "unit_id", "week_start", "reconstructed_cell_share", "admissible", "status", "reason"])
        frames = []
        for approach in self.approaches:
            for year in self.years:
                g = uw[(uw["approach"] == approach) & (uw["iso_year"] == year)].copy()
                units = sorted(g["unit_id"].astype(str).unique())
                weeks = pd.DatetimeIndex(sorted(g["week_start"].unique()))
                fac = self._factor(year, approach, units, weeks)
                fdf = pd.DataFrame({"unit_id": np.repeat(units, len(weeks)), "week_start": np.tile(weeks, len(units)),
                                    "factor": fac.ravel()})
                g["unit_id"] = g["unit_id"].astype(str)
                frames.append(g.merge(fdf, on=["unit_id", "week_start"], how="left"))
        t = pd.concat(frames, ignore_index=True).rename(columns={
            "week_start": "target_start", "iso_year": "target_iso_year", "iso_week": "target_iso_week",
            "k_mean_observed": "actual", "temporal_coverage": "coverage"})
        t = t.merge(cal.rename(columns={"week_start": "target_start"}), on="target_start", how="left")
        if pol is not None:
            pol = pol.rename(columns={"week_start": "target_start", "status": "policy_status",
                                      "reason": "policy_reason"}).astype({"unit_id": str})
            t = t.merge(pol, on=["approach", "unit_id", "target_start"], how="left")
        t["vacation_week_category"] = t["vacation_week_category"].astype(str)
        t["pair_ok"] = (t["coverage"] >= w.coverage.min_pair_coverage) & np.isfinite(t["actual"]) & np.isfinite(t["factor"])
        # Prévisions A (une seule version par cible) et contrôle d'unicité.
        a_max = 0
        for approach in self.approaches:
            a = read_forecasts(art.run_dir, "A", approach, ["method", "unit_id", "target_start", "value",
                                                            "issue_time_local", "horizon_weeks"])
            a_max = max(a_max, int(a.groupby(["method", "unit_id", "target_start"]).size().max()) if len(a) else 0)
            sel = t["approach"] == approach
            idx = pd.MultiIndex.from_arrays([t.loc[sel, "unit_id"], t.loc[sel, "target_start"]])
            for m, g in a.groupby("method"):
                pos = pd.MultiIndex.from_arrays([g["unit_id"], g["target_start"]])
                v = pd.Series(g["value"].to_numpy(), index=pos)
                v = v[~v.index.duplicated()].reindex(idx).to_numpy()
                t.loc[sel, f"levelA_{m}"] = v
                t.loc[sel, "a_horizon"] = pd.Series(g["horizon_weeks"].to_numpy(), index=pos)[
                    ~pos.duplicated()].reindex(idx).to_numpy()
        for m in self.a_methods:
            t[f"predA_{m}"] = t.get(f"levelA_{m}", np.nan) * t["factor"]
        self.checks["a_versions_max"] = a_max
        self.checks["factor_source"] = self.factor_source
        from periph.evaluation.metrics import congestion_class
        ev = self.art.settings.evaluation
        t["congestion_class"] = congestion_class(t["actual"].to_numpy(), ev.congestion_bins,
                                                 ev.congestion_labels).astype(str)
        t["tkey"] = np.arange(len(t), dtype=np.int32)
        return t

    def _build_eval(self, t: pd.DataFrame, approach: str, strategy: str) -> pd.DataFrame:
        f = read_forecasts(self.art.run_dir, strategy, approach)
        if f.empty:
            return pd.DataFrame()
        idx = pd.MultiIndex.from_arrays([t["unit_id"], t["target_start"]])
        pos = idx.get_indexer(pd.MultiIndex.from_arrays([f["unit_id"], f["target_start"]]))
        ok = pos >= 0
        f, pos = f[ok], pos[ok]
        pair = t["pair_ok"].to_numpy()[pos] & np.isfinite(f["value"].to_numpy())
        f, pos = f[pair], pos[pair]
        pred = f["value"].to_numpy() * t["factor"].to_numpy()[pos]
        out = pd.DataFrame({
            "method": pd.Categorical(f["method"]), "tkey": t["tkey"].to_numpy()[pos].astype(np.int32),
            "horizon_weeks": f["horizon_weeks"].to_numpy(np.int16),
            "issue_sequence": f["issue_sequence"].to_numpy(np.int16),
            "issue_date": pd.to_datetime(f["issue_time_local"]).dt.normalize().to_numpy(),
            "value": f["value"].to_numpy(np.float64), "pred": pred,
            "err": pred - t["actual"].to_numpy()[pos],
            "n_comparison_weeks": f["n_comparison_weeks"].to_numpy(np.int16)})
        return out

    def _common(self, t: pd.DataFrame, frames: dict[str, pd.DataFrame]) -> None:
        """Périmètre commun B/C : (unité, semaine, horizon) présents pour toutes les méthodes B et C, et A de
        référence disponible (même définition que l'évaluation de la simulation)."""
        ref_ok = np.isfinite(t[f"predA_{self.ref}"].to_numpy())
        keys, ok = {}, None
        for s, f in frames.items():
            if f.empty:
                continue
            k = f["tkey"].to_numpy(np.int64) * 64 + f["horizon_weeks"].to_numpy(np.int64)
            n_m = f["method"].nunique()
            u, c = np.unique(k, return_counts=True)
            full = u[c == n_m]
            ok = full if ok is None else np.intersect1d(ok, full)
            keys[s] = k
        for s, f in frames.items():
            if f.empty:
                continue
            f["in_common"] = np.isin(keys[s], ok) & ref_ok[f["tkey"].to_numpy()]

    # ------------------------------------------------------------------ accès
    @property
    def targets(self) -> pd.DataFrame:
        if self._targets is None:
            self._targets = pd.read_parquet(self.dir / "targets.parquet")
        return self._targets

    def a_long(self, approach: str | None = None, common: bool = True) -> pd.DataFrame:
        """Prévisions A au format long (une ligne par méthode, unité, cible comparable)."""
        t = self.targets
        if approach:
            t = t[t["approach"] == approach]
        t = t[t["pair_ok"]]
        if common:
            t = t[np.isfinite(t[f"predA_{self.ref}"])]
        frames = [t.assign(strategy="A", method=m, pred=t[f"predA_{m}"], err=t[f"predA_{m}"] - t["actual"],
                           horizon_weeks=t["a_horizon"]) for m in self.a_methods if f"predA_{m}" in t]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def load(self, approach: str, strategy: str, columns: list[str] | None = None, methods: list[str] | None = None,
             horizons: list[int] | None = None, common: bool = True, target_cols: list[str] | None = None,
             a_errors: list[str] | None = None) -> pd.DataFrame:
        """Lignes B ou C (filtres méthode / horizon), jointes aux colonnes cibles et erreurs A demandées."""
        p = self.dir / f"eval_{approach}_{strategy}.parquet"
        if not p.exists():
            return pd.DataFrame()
        filters = []
        if methods:
            filters.append(("method", "in", list(methods)))
        if horizons:
            filters.append(("horizon_weeks", "in", [int(h) for h in horizons]))
        if common:
            filters.append(("in_common", "==", True))
        f = pd.read_parquet(p, columns=columns, filters=filters or None)
        f["method"] = f["method"].astype(str) if "method" in f else None
        base = self.targets                    # tkey = position dans la table des cibles (toutes approches)
        tk = f["tkey"].to_numpy()
        for c in (target_cols or []):
            col = base[c]
            if col.dtype == object or isinstance(col.dtype, pd.CategoricalDtype):
                codes, cats = pd.factorize(col)               # chaînes -> catégories (mémoire)
                f[c] = pd.Categorical.from_codes(codes[tk], categories=cats)
            else:
                f[c] = col.to_numpy()[tk]
        for m in (a_errors or []):
            f[f"errA_{m}"] = base[f"predA_{m}"].to_numpy()[tk] - base["actual"].to_numpy()[tk]
            f[f"predA_{m}"] = base[f"predA_{m}"].to_numpy()[tk]
        f.insert(0, "strategy", strategy)
        f.insert(0, "approach", approach)
        return f

    def methods(self, strategy: str) -> list[str]:
        if strategy == "A":
            return list(self.a_methods)
        if strategy == "B":
            from periph.weekly.revision import expand_variants
            return [v.name for v in expand_variants(self.w.correction.variants)]
        return [m.name for m in self.w.rolling.methods]
