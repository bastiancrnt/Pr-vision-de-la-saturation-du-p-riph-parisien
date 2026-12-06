"""Panel hebdomadaire de la campagne : lecture seule des artefacts du pipeline et de l'exécution de référence.

Sources (aucune n'est recalculée ni modifiée) :
- `<run>/weekly/coverage/unit_weeks_policy.parquet` : politique adaptative de l'exécution (semaine exploitable
  `train_ok`, niveau appris `y` = observé + reconstruit, part reconstruite, erreur estimée, statut, motif) ;
  à défaut, recalculée par `periph.weekly.training_policy.build_policy_tables` avec la configuration de l'exécution ;
- `<processed>/weekly_reconstruction/{segment,ring}_weeks.parquet` : moyenne observée seule, couverture brute,
  troncature aux bords de la grille, journées entièrement manquantes ;
- `<processed>/weekly/calendar_weeks.parquet` et `calendar/daily.parquet` : variables calendaires (D8, D19) ;
  les catégories de vacances ne sont jamais reconstruites ici (D8) : seuls le type de vacances (libellé de la
  période scolaire) et des descripteurs de position sont ajoutés ;
- `<processed>/topology/segments.parquet` : position topologique des tronçons dans chaque anneau.

Séries hebdomadaires (une valeur par unité-semaine, NaN si non disponible — jamais 0) :
- `adaptive` : niveau appris par A (semaines exploitables de la politique, reconstruites comprises) ;
- `observed_strict` : moyenne des seules observations réelles, couverture brute >= `data.observed_min_coverage` ;
- `observed_complete_only` : semaines exploitables non reconstruites (observations réelles uniquement).
Garde-fou D11 : toute semaine se terminant après `period.max_date` ou d'année ISO >= 2026 est retirée dès la
lecture (effectif publié), puis l'absence de 2026 est vérifiée.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from periph.weekly.calendar_weeks import SEASON_OF_MONTH, day_attributes, week_table

log = logging.getLogger("periph.weekly_stats")

SERIES = ("adaptive", "observed_strict", "observed_complete_only")
SERIES_LABEL = {"adaptive": "observé + reconstruit (série de A)", "observed_strict": "observations réelles (couverture "
                "brute suffisante)", "observed_complete_only": "semaines exploitables non reconstruites"}
VACATION_PHASES = ["pre_vacances", "vacances_debut", "vacances", "vacances_fin", "rentree"]
VACATION_TYPES = ["noel", "hiver", "printemps", "ete", "toussaint", "autre"]
ORIGIN = pd.Timestamp("2000-01-03")          # lundi de référence pour l'indice de semaine


def _read(path: Path, wanted: list[str] | None = None) -> pd.DataFrame | None:
    if not path.exists():
        return None
    if wanted is None:
        return pd.read_parquet(path)
    names = pq.read_schema(path).names
    return pd.read_parquet(path, columns=[c for c in wanted if c in names])


def week_index(ws) -> np.ndarray:
    return np.asarray(((pd.DatetimeIndex(pd.to_datetime(ws)) - ORIGIN) // pd.Timedelta(days=7)).astype(np.int64))


# =========================================================================== calendrier enrichi
def _norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return s


def vacation_type_of(description: str) -> str:
    d = _norm_text(description)
    if "noel" in d:
        return "noel"
    if "hiver" in d:
        return "hiver"
    if "printemps" in d or "paques" in d:
        return "printemps"
    if re.search(r"\bete\b", d) or "grandes" in d:
        return "ete"
    if "toussaint" in d:
        return "toussaint"
    return "autre"


def vacation_types(weeks: pd.DataFrame, periods: pd.DataFrame) -> np.ndarray:
    """Type de vacances associé à chaque semaine (libellé de la période scolaire) ; la catégorie D8 est lue, jamais
    recalculée : rentrée -> période dont la reprise tombe dans la semaine ; pré-vacances -> période qui commence dans
    les 7 jours suivant le lundi ; semaines de vacances -> période qui recouvre le plus de jours de la semaine."""
    out = np.full(len(weeks), "aucune", dtype=object)
    if periods is None or periods.empty:
        return out
    per = periods.assign(type=periods["Description"].map(vacation_type_of))
    deb = pd.DatetimeIndex(per["debut"])
    fin = pd.DatetimeIndex(per["fin"])
    for i, (ws, cat) in enumerate(zip(pd.DatetimeIndex(weeks["week_start"]), weeks["vacation_week_category"].astype(str))):
        we = ws + pd.Timedelta(days=7)
        lo = np.maximum(deb.values, np.datetime64(ws))
        hi = np.minimum(fin.values, np.datetime64(we))
        overlap = (hi - lo) / np.timedelta64(1, "D")
        overlap = np.where(overlap > 0, overlap, 0)
        typ = None
        if cat == "rentree":
            m = (fin >= ws) & (fin < we)
            typ = per["type"][np.asarray(m)].iloc[0] if m.any() else None
        elif cat == "pre_vacances":
            m = (deb > ws) & (deb <= we)
            typ = per["type"][np.asarray(m)].iloc[0] if m.any() else None
        if typ is None and overlap.max() > 0:
            typ = per["type"].iloc[int(np.argmax(overlap))]
        if typ is not None:
            out[i] = typ
    return out


def enrich_weeks(weeks: pd.DataFrame, daily: pd.DataFrame, periods: pd.DataFrame | None, cfg) -> pd.DataFrame:
    """Descripteurs calendaires hebdomadaires supplémentaires (positions des fériés et ponts, type de vacances,
    semaines adjacentes) ; aucune information de trafic."""
    w = weeks.sort_values("week_start").reset_index(drop=True).copy()
    w["vacation_week_category"] = w["vacation_week_category"].astype(str)
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["week_start"] = d["date"] - pd.to_timedelta(d["dow"].astype(int), unit="D")
    hol = d[d["is_holiday"].astype(bool)]

    def pos(dows: list[int]) -> str:
        if not dows:
            return "aucun"
        if len(dows) > 1:
            return "plusieurs"
        x = dows[0]
        return "lundi" if x == 0 else ("vendredi" if x == 4 else ("week-end" if x >= 5 else "mardi-jeudi"))

    hpos = hol.groupby("week_start")["dow"].apply(lambda s: pos(sorted(int(x) for x in s)))
    hname = hol.groupby("week_start")["holiday_name"].apply(lambda s: " ; ".join(sorted(map(str, s))))
    hname_wd = hol[hol["dow"] < 5].groupby("week_start")["holiday_name"].apply(lambda s: " ; ".join(sorted(map(str, s))))
    br = d[d["is_bridge_day"].astype(bool)]
    bpos = br.groupby("week_start")["dow"].apply(lambda s: pos(sorted(int(x) for x in s)))
    w["holiday_position"] = w["week_start"].map(hpos).fillna("aucun")
    w["holiday_names"] = w["week_start"].map(hname).fillna("")
    w["holiday_names_weekday"] = w["week_start"].map(hname_wd).fillna("")
    w["bridge_position"] = w["week_start"].map(bpos).fillna("aucun")
    w["has_holiday"] = w["n_holidays"] > 0
    w["has_holiday_weekday"] = w["n_holidays_weekday"] > 0
    w["has_holiday_weekend"] = (w["n_holidays_weekend"] > 0) & (w["n_holidays_weekday"] == 0)
    w["has_bridge"] = w["n_bridge_days"] > 0
    w["has_school_bridge"] = w["n_school_bridge_days"] > 0
    w["is_vacation_week"] = w["vacation_week_category"].isin(["vacances_debut", "vacances", "vacances_fin"])
    w["vacation_type"] = vacation_types(w, periods)
    w.loc[~w["vacation_week_category"].isin(VACATION_PHASES) & (w["n_vacation_days"] == 0), "vacation_type"] = "aucune"
    bins = sorted(int(b) for b in cfg.calendar.vacation_days_bins)      # ex. [0, 1, 3, 5, 7] -> 0, 1, 2-3, 4-5, 6-7
    labels = [str(bins[0])] + [f"{bins[i - 1] + 1}-{bins[i]}" if bins[i] > bins[i - 1] + 1 else str(bins[i])
                               for i in range(1, len(bins))]
    w["vacation_days_class"] = pd.cut(w["n_vacation_days"], [bins[0] - 0.5] + [b + 0.5 for b in bins],
                                      labels=labels).astype(str)
    w["season"] = w["month"].map(SEASON_OF_MONTH)
    w["week_idx"] = week_index(w["week_start"])
    for side, shift in (("prev", 1), ("next", -1)):
        s = w.set_index("week_idx")
        idx = w["week_idx"] - shift
        w[f"{side}_category"] = s["vacation_week_category"].reindex(idx).to_numpy()
        w[f"{side}_holiday_weekday"] = s["has_holiday_weekday"].reindex(idx).fillna(False).to_numpy(bool)
        w[f"{side}_bridge"] = s["has_bridge"].reindex(idx).fillna(False).to_numpy(bool)
        w[f"{side}_vacation"] = s["is_vacation_week"].reindex(idx).fillna(False).to_numpy(bool)
    w["ordinary"] = ((w["vacation_week_category"] == "normale") & ~w["has_holiday"] & ~w["has_bridge"]
                     & ~w["has_school_bridge"])
    return w


# =========================================================================== panel
@dataclass
class Panel:
    cfg: object
    art: object
    frame: pd.DataFrame                    # toutes les unités-semaines lues (approches, sens, années ISO)
    weeks: pd.DataFrame                    # calendrier hebdomadaire enrichi
    topo: pd.DataFrame                     # unit_id (iu_ac), direction, position, ring_size, libelle, selected
    removed: pd.DataFrame                  # lignes retirées à la lecture (garde-fou 2026, bords) et motif
    sources: dict = field(default_factory=dict)
    a_methods: list = field(default_factory=list)
    a_reference: str = ""

    def data(self, approach: str, series: str | None = None, years: list[int] | None = None,
             directions: list[str] | None = None) -> pd.DataFrame:
        """Unités-semaines du périmètre (bords exclus selon la configuration) ; `y` = série demandée."""
        series = series or self.cfg.data.main_series
        f = self.frame
        m = (f["approach"] == approach) & f["in_scope"]
        if years is not None:
            m &= f["iso_year"].isin(years)
        if directions is not None:
            m &= f["direction"].isin(directions)
        out = f[m].copy()
        out["y"] = out[series]
        return out.reset_index(drop=True)

    def directions(self) -> list[str]:
        return [d for d in self.cfg.scope.directions if d in set(self.frame["direction"])]

    def approaches(self) -> list[str]:
        return [a for a in self.cfg.scope.approaches if a in set(self.frame["approach"])]


def _signature(cfg, files: list[Path]) -> str:
    items = {"run": str(cfg.run_dir), "data": cfg.raw["data"], "period": json.loads(json.dumps(cfg.raw["period"],
                                                                                             default=str)),
             "scope": cfg.raw["scope"], "calendar_bins": cfg.raw["calendar"]["vacation_days_bins"],
             "files": [(str(p), p.stat().st_size, int(p.stat().st_mtime)) for p in files if p.exists()],
             "version": 1}
    return hashlib.sha256(json.dumps(items, sort_keys=True, default=str).encode()).hexdigest()[:16]


def load_panel(cfg, use_cache: bool = True) -> Panel:
    from periph.run_analysis.context import RunArtifacts
    art = RunArtifacts.open(cfg.run_dir)
    if art.settings is None:
        raise RuntimeError(f"configuration de l'exécution illisible : {art.config_error}")
    if art.processed is None:
        raise RuntimeError(f"artefacts partagés introuvables : {art.settings.paths.processed_dir}")
    s = art.settings
    P = art.processed.path
    files = {"policy": art.path("weekly/coverage/unit_weeks_policy.parquet"),
             "segment_weeks": P("weekly_reconstruction/segment_weeks.parquet"),
             "ring_weeks": P("weekly_reconstruction/ring_weeks.parquet"),
             "units_weekly": P("weekly/units_weekly.parquet"), "calendar_weeks": P("weekly/calendar_weeks.parquet"),
             "daily": P("calendar/daily.parquet"), "topology": P("topology/segments.parquet"),
             "selection": P("segments_selection.parquet")}
    w = s.weekly_forecast
    a_methods = [m.name for m in w.annual.methods]
    cache_dir = cfg.output_dir / "cache"
    sig = _signature(cfg, list(files.values()))
    cpath = cache_dir / f"panel_{sig}"
    if use_cache and (cpath / "frame.parquet").exists():
        log.info("Panel lu dans le cache %s", cpath)
        rd = lambda n: pd.read_parquet(cpath / f"{n}.parquet")  # noqa: E731
        return Panel(cfg, art, rd("frame"), rd("weeks"), rd("topo"), rd("removed"),
                     json.loads((cpath / "sources.json").read_text(encoding="utf-8")), a_methods,
                     w.annual.reference_method)
    sources = {k: str(v) for k, v in files.items()}

    # ------------------------------------------------------------------ politique de l'exécution
    policy = _read(files["policy"])
    if policy is None:
        from periph.weekly.training_policy import build_policy_tables
        weekly = _read(files["units_weekly"])
        recon = {n: _read(files[n]) for n in ("segment_weeks", "ring_weeks")}
        if weekly is None or recon["segment_weeks"] is None:
            raise RuntimeError("ni politique de l'exécution ni tables de reconstruction : lancer d'abord le pipeline")
        policy = pd.concat(build_policy_tables(w, {a: g for a, g in weekly.groupby("approach")}, recon).values(),
                           ignore_index=True)
        sources["policy"] = "recalculée (build_policy_tables, configuration de l'exécution)"
    policy["unit_id"] = policy["unit_id"].astype(str)
    policy["week_start"] = pd.to_datetime(policy["week_start"])

    # ------------------------------------------------------------------ reconstruction (observé seul, couverture)
    want = ["approach", "unit_id", "week_start", "truncated", "raw_coverage", "n_full_missing_days", "n_closed_hours",
            "k_mean_observed", "k_mean_adaptive", "n_hours_expected", "share_segments_used", "max_gap_hours",
            "n_days_knn", "n_days_calendar_coefficient"]
    rec = [r for r in (_read(files["segment_weeks"], want), _read(files["ring_weeks"], want)) if r is not None]
    if not rec:
        raise RuntimeError("tables weekly_reconstruction absentes : lancer l'étape weekly_reconstruction")
    rec = pd.concat(rec, ignore_index=True)
    rec["unit_id"] = rec["unit_id"].astype(str)
    rec["week_start"] = pd.to_datetime(rec["week_start"])
    rec = rec.rename(columns={"k_mean_observed": "k_observed", "k_mean_adaptive": "k_adaptive_all"})
    f = policy.merge(rec, on=["approach", "unit_id", "week_start"], how="left")
    uw = _read(files["units_weekly"], ["approach", "unit_id", "week_start", "temporal_coverage", "cell_coverage"])
    if uw is not None:
        uw["unit_id"] = uw["unit_id"].astype(str)
        uw["week_start"] = pd.to_datetime(uw["week_start"])
        f = f.merge(uw.rename(columns={"temporal_coverage": "legacy_temporal_coverage",
                                       "cell_coverage": "legacy_cell_coverage"}),
                    on=["approach", "unit_id", "week_start"], how="left")

    # ------------------------------------------------------------------ garde-fou 2026 (D11) et bords
    max_ts = pd.Timestamp(cfg.max_date)
    f["week_end"] = pd.to_datetime(f["week_end"])
    bad = (f["week_end"] > max_ts) | (f["iso_year"] >= 2026)
    removed = [pd.DataFrame({"reason": "garde-fou 2026 / date maximale", "n_unit_weeks": [int(bad.sum())],
                             "first_week": [f.loc[bad, "week_start"].min()], "last_week": [f.loc[bad, "week_start"].max()]})]
    f = f[~bad].copy()
    if (f["week_end"] > max_ts).any() or (f["iso_year"] >= 2026).any():
        raise RuntimeError("garde-fou D11 : des semaines de 2026 subsistent")
    dev_start = pd.Timestamp(s.periods.development_start)
    f["truncated"] = f["truncated"].fillna(False).astype(bool) | (f["week_start"] < dev_start)
    f["boundary"] = f["truncated"]
    nb = f["boundary"]
    removed.append(pd.DataFrame({"reason": "semaine ISO tronquée au bord de la période",
                                 "n_unit_weeks": [int(nb.sum())], "first_week": [f.loc[nb, "week_start"].min()],
                                 "last_week": [f.loc[nb, "week_start"].max()]}))

    # ------------------------------------------------------------------ séries
    thr = float(cfg.data.observed_min_coverage)
    train = f["train_ok"].fillna(False).astype(bool)
    recd = f["reconstructed"].fillna(False).astype(bool)
    f["adaptive"] = np.where(train, f["y"], np.nan)
    f["observed_strict"] = np.where((f["raw_coverage"] >= thr) & np.isfinite(f["k_observed"]), f["k_observed"], np.nan)
    f["observed_complete_only"] = np.where(train & ~recd, f["y"], np.nan)
    f = f.drop(columns=["y"])
    f["used"] = train
    f["reconstructed_used"] = train & recd
    f["admissible"] = f["admissible"].fillna(False).astype(bool)
    f["in_scope"] = f["iso_year"].isin(cfg.years) & f["direction"].isin(cfg.scope.directions) \
        & f["approach"].isin(cfg.scope.approaches)
    if cfg.period.exclude_boundary_weeks:
        f["in_scope"] &= ~f["boundary"]

    # ------------------------------------------------------------------ calendrier
    daily = _read(files["daily"])
    if daily is None:
        raise RuntimeError("calendar/daily.parquet absent : lancer l'étape calendar")
    weeks = _read(files["calendar_weeks"])
    if weeks is None:
        weeks = week_table(day_attributes(daily, s.time.source_timezone))
    periods = None
    try:
        from periph.features.calendar import load_vacation_periods
        periods, _, _ = load_vacation_periods(s.paths.vacations)
    except (OSError, KeyError, ValueError) as exc:
        log.warning("Périodes de vacances illisibles (%s) : type de vacances indisponible", exc)
    weeks = enrich_weeks(weeks, daily, periods, cfg)
    weeks = weeks[weeks["week_end"] <= max_ts].reset_index(drop=True)
    keep = [c for c in weeks.columns if c not in f.columns or c == "week_start"]
    f = f.merge(weeks[keep], on="week_start", how="left")
    f["week_idx"] = week_index(f["week_start"])

    # ------------------------------------------------------------------ topologie
    topo = _read(files["topology"])
    sel = _read(files["selection"], ["iu_ac", "selected"])
    topo = topo.rename(columns={"iu_ac": "unit_id"})
    topo["unit_id"] = topo["unit_id"].astype(str)
    if sel is not None:
        sel = sel.rename(columns={"iu_ac": "unit_id"}).astype({"unit_id": str})
        topo = topo.merge(sel, on="unit_id", how="left")
        topo["selected"] = topo["selected"].fillna(False).astype(bool)
    keep_t = [c for c in ["unit_id", "direction", "position", "ring_size", "libelle", "selected"] if c in topo.columns]
    topo = topo[keep_t]
    seg = f["approach"] == "segment"
    f = f.merge(topo[["unit_id", "position", "ring_size"]], on="unit_id", how="left") if seg.any() else f

    f = f.sort_values(["approach", "unit_id", "week_start"]).reset_index(drop=True)
    removed = pd.concat(removed, ignore_index=True)
    panel = Panel(cfg, art, f, weeks, topo, removed, sources, a_methods, w.annual.reference_method)
    cpath.mkdir(parents=True, exist_ok=True)
    for n, t in (("frame", f), ("weeks", weeks), ("topo", topo), ("removed", removed)):
        t.to_parquet(cpath / f"{n}.parquet", index=False)
    (cpath / "sources.json").write_text(json.dumps(sources, indent=1), encoding="utf-8")
    return panel


def topological_distance(topo: pd.DataFrame, units: list[str]) -> np.ndarray:
    """Distance topologique cyclique (nombre de tronçons) entre tronçons d'un même anneau ; NaN si inconnue."""
    t = topo.set_index("unit_id").reindex(units)
    p = t["position"].to_numpy("float64")
    n = t["ring_size"].to_numpy("float64")
    d = np.abs(p[:, None] - p[None, :])
    size = np.nanmax(n) if np.isfinite(n).any() else np.nan
    return np.minimum(d, size - d)
