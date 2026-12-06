#!/usr/bin/env python
"""Étude de la reconstruction adaptative des semaines incomplètes (analyse indépendante du pipeline).

Lit les artefacts de préparation (`python -m periph run --steps prepare` déjà exécuté) sans les modifier,
n'utilise jamais 2026, ne change aucun seuil de production. Étapes :
  1. typologie des interruptions réelles, vérification des couvertures (00, 01) ;
  2. criblage sur 2020-2023 (méthodes horaires, grille KNN comportementale) -> variantes retenues ;
  3. campagne principale (tous scénarios, 2020-2023 et 2024-2025, cadres historique et temps réel) ;
  4. métriques, analyse conditionnelle, fiabilité, politiques P1/P2/P3, rapport Markdown.
Résultats : reports/analyse_reconstruction_hebdomadaire/ ; cache : <processed_dir>/recovery_cache/.

Usage :
    python analyse_reconstruction_hebdomadaire.py --mode quick
    python analyse_reconstruction_hebdomadaire.py --mode full
    python analyse_reconstruction_hebdomadaire.py --mode quick --set cases_per_scenario=30 --set seed=7
    python analyse_reconstruction_hebdomadaire.py --typology-only
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from periph.artifacts import code_fingerprint, file_fingerprint  # noqa: E402
from periph.config import DEFAULT_CONFIG_PATH  # noqa: E402
from periph.recovery import report as R  # noqa: E402
from periph.recovery.campaign import Campaign, StagePlan, StageResult  # noqa: E402
from periph.recovery.config import RecoveryConfig, build_config, parse_override  # noqa: E402
from periph.recovery.daily_methods import behaviour_grid, hybrid_specs, spec_from_name, specs_frame  # noqa: E402
from periph.recovery.data import RecoveryData, load_recovery_data  # noqa: E402
from periph.recovery.masks import BatchBuilder, Eligibility, scenario_list  # noqa: E402
from periph.recovery.metrics import (best_by, conditional_tables, daily_metrics, hourly_metrics,  # noqa: E402
                                     mark_common_set, rank_methods, weekly_metrics)
from periph.recovery.policies import classify, summarize  # noqa: E402
from periph.recovery.reliability import reliability_analysis  # noqa: E402
from periph.recovery.typology import build_typology  # noqa: E402
from periph.run_context import setup_logging  # noqa: E402

log = logging.getLogger("periph.recovery")

RECOVERY_MODULES = ("periph.recovery.campaign", "periph.recovery.config", "periph.recovery.daily_methods",
                    "periph.recovery.data", "periph.recovery.descriptors", "periph.recovery.hourly_methods",
                    "periph.recovery.masks")
DEFAULTS = {"filler": "M3_profil_cal_adj_jour", "m6": "M6_combo_k5_weighted", "spatial": "M2_d4_residcorr"}
STAGE_TABLES = ("weekly", "daily", "hourly", "timings", "cases")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="configuration du pipeline (lecture seule)")
    ap.add_argument("--out", type=Path, default=Path("reports/analyse_reconstruction_hebdomadaire"))
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="CLE=VALEUR",
                    help="surcharge d'un paramètre de RecoveryConfig (valeur JSON si possible)")
    ap.add_argument("--no-cache", action="store_true", help="recalculer les campagnes même si un cache existe")
    ap.add_argument("--typology-only", action="store_true", help="seulement la typologie et les couvertures")
    return ap.parse_args()


# =========================================================================== cache des étapes
class StageCache:
    def __init__(self, root: Path, base_key: str, enabled: bool) -> None:
        self.root, self.base_key, self.enabled = root, base_key, enabled

    def key(self, stage: str, plan: dict) -> Path:
        h = hashlib.sha256(json.dumps([self.base_key, stage, plan], sort_keys=True, default=str).encode()).hexdigest()[:16]
        return self.root / f"{stage}_{h}"

    def get(self, stage: str, plan: dict, compute) -> dict[str, pd.DataFrame]:
        d = self.key(stage, plan)
        files = {t: d / f"{t}.parquet" for t in STAGE_TABLES}
        if self.enabled and all(p.exists() for p in files.values()):
            log.info("Étape %s : résultats lus dans le cache %s", stage, d)
            return {t: pd.read_parquet(p) for t, p in files.items()}
        out = compute()
        d.mkdir(parents=True, exist_ok=True)
        for t, p in files.items():
            R._parquet_safe(out.get(t, pd.DataFrame())).to_parquet(p, index=False, compression="zstd")
        (d / "plan.json").write_text(json.dumps(plan, indent=2, default=str), encoding="utf-8")
        return out


def run_stage(campaign: Campaign, builder: BatchBuilder, scenarios, n_cases: int, oos_share: float,
              plan: StagePlan) -> dict[str, pd.DataFrame]:
    result = StageResult()
    for sc in scenarios:
        batch = builder.build(sc, n_cases, oos_share, salt=plan.name)
        campaign.run_batch(batch, plan, result)
    frames = result.frames()
    if not frames["weekly"].empty:
        frames["weekly"] = mark_common_set(frames["weekly"])
    return frames


def plan_dict(plan: StagePlan) -> dict:
    return {"name": plan.name, "partial_day_method": plan.partial_day_method,
            "hybrid_spatial_method": plan.hybrid_spatial_method, "hourly_methods": plan.hourly_methods,
            "behaviour_specs": [dataclasses.asdict(s) for s in plan.behaviour_specs]}


def first_or(df: pd.DataFrame, default: str) -> str:
    return str(df["method"].iat[0]) if len(df) else default


# =========================================================================== étapes
def write_typology(data: RecoveryData, cfg: RecoveryConfig, w: R.Writer):
    typo = build_typology(data, cfg.reference_depth, cfg.peak_hours)
    for name, table in typo.tables.items():
        sub = "00_qualite" if name.startswith(("coverage_", "diagnosis_")) else "01_typologie_interruptions"
        w.csv(table, sub, name)
    w.csv(typo.ring_weeks, "01_typologie_interruptions", "cercles_semaines_reels")
    w.parquet(typo.segment_weeks, "troncons_semaines_reels")
    w.parquet(typo.gaps, "interruptions_reelles")
    R.plot_usable_share(typo.tables["coverage_verification_by_year"], None, w, "00_qualite", "semaines_utilisables_par_annee")
    R.plot_gap_durations(typo.gaps, w)
    R.plot_missing_by_month(typo.tables["missing_by_year_month"], w)
    R.plot_simultaneity(typo.tables["simultaneous_missing_share_hours"], w)
    return typo


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    setup_logging(args.out / "execution.log")
    t_start = time.perf_counter()
    overrides = dict(parse_override(x) for x in args.overrides)
    cfg = build_config(args.mode, overrides)
    if args.no_cache:
        cfg.use_cache = False
    data = load_recovery_data(args.config)
    w = R.Writer(args.out)
    meta = {"mode": cfg.mode, "config": cfg.to_dict(), "pipeline_config": str(args.config),
            "n_target_segments": int(len(data.tcols)),
            "n_target_by_direction": pd.Series(data.t_direction).value_counts().to_dict(),
            "grid": [str(data.grid.start_utc), str(data.grid.end_utc)],
            "fit_period_rows": int(data.fit_rows.sum()), "pipeline_thresholds": {
                **dataclasses.asdict(data.settings.weekly_forecast.coverage),
                "reconstruction_max_gap_hours": data.settings.reconstruction.max_gap_hours}}

    w.h("Analyse de la reconstruction hebdomadaire adaptative — rapport généré automatiquement", 1)
    w.p(f"Mode `{cfg.mode}`, graine {cfg.seed}. Tronçons cibles : {len(data.tcols)} "
        f"({meta['n_target_by_direction']}). Aucune donnée 2026 lue. Aucun seuil du pipeline modifié. "
        "Aucune interprétation n'est rédigée dans ce rapport : chiffres uniquement.")

    # ------------------------------------------------------------------ 1. typologie
    log.info("== Typologie des interruptions réelles")
    typo = write_typology(data, cfg, w)
    w.h("0. Définitions et vérification des couvertures")
    w.table(typo.tables["coverage_definitions"])
    v = typo.tables["coverage_verification_by_year"]
    w.table(v[(v["year_convention"] == "start_year") & ~v["truncated_weeks_excluded"]].drop(
        columns=["year_convention", "truncated_weeks_excluded"]))
    if "coverage_vs_pipeline_artifact" in typo.tables:
        w.p("Comparaison avec `weekly/units_weekly.parquet` du pipeline :")
        w.table(typo.tables["coverage_vs_pipeline_artifact"])
    w.h("1. Interruptions réelles")
    g = typo.tables["gaps_by_class_year_direction"]
    w.table(g.pivot_table(index=["year", "direction"], columns="gap_class", values="n_gaps", observed=False)
            .reset_index(), max_rows=20, floatfmt="{:.0f}")
    w.p("Motif principal des semaines-cercles non utilisables (P1), par année :")
    rr = typo.tables["ring_week_reasons_by_year"]
    w.table(rr.pivot_table(index=["start_year", "direction"], columns="reason", values="n_ring_weeks", fill_value=0)
            .reset_index(), max_rows=20, floatfmt="{:.0f}")
    w.p("Indicateurs par année (dont 2023) :")
    w.table(typo.tables["diagnosis_ring_weeks_by_year"], max_rows=20)
    if args.typology_only:
        _finish(w, meta, t_start)
        return 0

    # ------------------------------------------------------------------ 2. criblage
    elig = Eligibility(data, cfg)
    builder = BatchBuilder(data, cfg, elig)
    campaign = Campaign(data, cfg)
    elig_tab = pd.DataFrame([{"period": p, "eligible_segment_weeks": int((elig.seg_ok & (elig.period == p)[:, None]).sum()),
                              "eligible_ring_weeks": int((elig.ring_ok & (elig.period == p)[:, None]).sum()),
                              "segment_week_patterns": int((elig.seg_pattern & (elig.period == p)[:, None]).sum()),
                              "ring_week_patterns": int((elig.ring_pattern & (elig.period == p)[:, None]).sum())}
                             for p in ("dev", "oos")])
    w.csv(elig_tab, "02_masquages", "unites_eligibles")
    base_key = "|".join([cfg.fingerprint(), code_fingerprint(RECOVERY_MODULES),
                         file_fingerprint(data.settings.paths.processed_dir / "panel.npz")])
    cache = StageCache(data.settings.paths.processed_dir / "recovery_cache", base_key, cfg.use_cache)

    log.info("== Criblage (2020-2023)")
    screen_plan = StagePlan("screening", behaviour_grid(cfg), DEFAULTS["filler"], None)
    screen_sc = scenario_list(cfg, {"isolee", "dispersee", "longue"})
    screen = cache.get("screening", plan_dict(screen_plan),
                       lambda: run_stage(campaign, builder, screen_sc, cfg.screening_cases, 0.0, screen_plan))
    sw = screen["weekly"]
    r_hourly = rank_methods(sw, {"isolee", "dispersee"}, ("M1", "M2", "M3"))
    r_m6 = rank_methods(sw, {"longue"}, ("M6",))
    r_m2_long = rank_methods(sw, {"longue"}, ("M2",))
    filler = cfg.partial_day_method if cfg.partial_day_method != "auto" else first_or(r_hourly, DEFAULTS["filler"])
    top_m6 = r_m6["method"].head(cfg.behaviour_top_n).tolist() or [DEFAULTS["m6"]]
    hybrid_spatial = first_or(r_m2_long, DEFAULTS["spatial"])
    selection = {"partial_day_method": filler, "behaviour_top": top_m6, "hybrid_base": top_m6[0],
                 "hybrid_spatial_method": hybrid_spatial,
                 "selection_rule": "MAE hebdomadaire, tronçons, 2020-2023, cadre historique (jamais 2024-2025)"}
    w.json(selection, "04_knn", "variantes_retenues_criblage")
    w.csv(r_hourly, "03_comparaison_methodes", "criblage_rang_methodes_horaires")
    w.csv(r_m6, "04_knn", "criblage_rang_M6")
    w.csv(r_m2_long, "04_knn", "criblage_rang_M2_journees_entieres")
    R.plot_k_comparison(r_m6, w)

    # ------------------------------------------------------------------ 3. campagne principale
    log.info("== Campagne principale")
    specs = [spec_from_name(n) for n in top_m6] + hybrid_specs(spec_from_name(top_m6[0]), cfg)
    main_plan = StagePlan("main", specs, filler, hybrid_spatial)
    main_sc = scenario_list(cfg)
    res = cache.get("main", plan_dict(main_plan),
                    lambda: run_stage(campaign, builder, main_sc, cfg.cases_per_scenario, cfg.oos_share, main_plan))
    weekly, daily, hourly, timings, cases = (res[t] for t in STAGE_TABLES)
    w.csv(specs_frame(specs), "04_knn", "specifications_M6_M7")
    w.csv(pd.DataFrame([{"scenario": s.name, "family": s.family, "kind": s.kind, **s.params} for s in main_sc]),
          "02_masquages", "scenarios")
    w.csv(cases.groupby(["scenario", "family", "period"]).agg(
        n_cases=("case_id", "size"), mean_masked_cells=("n_cells_masked_target", "mean"),
        max_masked_cells=("n_cells_masked_target", "max")).reset_index(), "02_masquages", "cas_par_scenario")
    w.parquet(cases, "cas_masquage")
    if cfg.save_case_tables:
        w.parquet(weekly, "erreurs_hebdomadaires_par_cas")
        w.parquet(daily, "erreurs_journalieres_par_cas")

    # ------------------------------------------------------------------ 4. métriques
    m_overall = weekly_metrics(weekly, ["level", "framework", "period", "method"])
    m_family = weekly_metrics(weekly, ["level", "framework", "period", "family", "method"])
    m_scen = weekly_metrics(weekly, ["level", "framework", "period", "family", "scenario", "method"])
    w.csv(m_overall, "05_erreurs_hebdomadaires", "metriques_hebdo_global")
    w.csv(m_family, "05_erreurs_hebdomadaires", "metriques_hebdo_par_famille")
    w.csv(m_scen, "05_erreurs_hebdomadaires", "metriques_hebdo_par_scenario")
    best = best_by(m_scen[m_scen["scope"] == "all_cases"], ["level", "framework", "period", "scenario"])
    w.csv(best, "03_comparaison_methodes", "meilleure_methode_par_scenario")

    ranks_all = rank_methods(weekly, set(weekly["family"].unique()), ("",))
    rep = ["M0_aucune"]
    for prefix in (("M1",), ("M2",), ("M3",), ("M4", "M5", "M6", "M7", "D_", "W_")):
        rep.append(first_or(ranks_all[ranks_all["method"].str.startswith(prefix)], rep[0]))
    real = rank_methods(weekly, {"realiste"}, ("",))
    policy_method = cfg.policy_method if cfg.policy_method != "auto" else first_or(
        real[real["mean_success_rate"] >= 0.95], rep[-1])
    rep = list(dict.fromkeys(rep + [policy_method]))
    w.json({"representative_methods": rep, "policy_method": policy_method,
            "rule": "meilleure MAE hebdo 2020-2023 (historique, tronçons) ; politique : scénario réaliste, "
                    "taux de réussite moyen >= 0,95"}, "03_comparaison_methodes", "methodes_representatives")
    w.csv(ranks_all, "03_comparaison_methodes", "rang_methodes_dev_tous_scenarios")
    m_dev_seg = m_scen[(m_scen["level"] == "segment") & (m_scen["framework"] == "historical") & (m_scen["period"] == "dev")]
    R.plot_method_heatmap(m_dev_seg, rep, w)
    tim = timings.groupby(["method", "framework"]).agg(seconds=("seconds", "sum"), n_items=("n_items", "sum")).reset_index()
    tim["microseconds_per_item"] = 1e6 * tim["seconds"] / tim["n_items"].clip(lower=1)
    w.csv(tim, "03_comparaison_methodes", "temps_calcul")

    cond = conditional_tables(weekly, rep)
    w.csv(cond, "05_erreurs_hebdomadaires", "analyse_conditionnelle")
    R.plot_lines_by_bin(cond, "missing_h_bin", rep, w, "05_erreurs_hebdomadaires", "mae_selon_heures_manquantes",
                        "Erreur hebdomadaire selon le nombre d'heures manquantes (2020-2023)", "heures manquantes")
    R.plot_lines_by_bin(cond, "max_gap_bin", rep, w, "05_erreurs_hebdomadaires", "mae_selon_duree_max_interruption",
                        "Erreur hebdomadaire selon la durée maximale d'interruption (2020-2023)", "durée maximale (h)")
    R.plot_lines_by_bin(cond, "spatial_availability_bin", rep, w, "03_comparaison_methodes",
                        "mae_selon_disponibilite_spatiale",
                        "Erreur hebdomadaire selon la disponibilité des voisins pendant les heures manquantes",
                        "part des heures manquantes avec au moins un voisin observé")
    spatial = m_family[m_family["method"].str.startswith("M2_") & (m_family["scope"] == "all_cases")]
    w.csv(spatial, "03_comparaison_methodes", "comparaison_profondeurs_ponderations_spatiales")

    w.csv(daily_metrics(daily, ["framework", "period", "family", "method", "approach"]),
          "06_erreurs_journalieres", "metriques_journalieres_par_famille")
    w.csv(daily_metrics(daily, ["framework", "period", "scenario", "method", "approach"]),
          "06_erreurs_journalieres", "metriques_journalieres_par_scenario")
    dl = daily[daily["day_level"]]
    approach_cmp = daily_metrics(dl, ["framework", "period", "approach", "method"])
    w.csv(approach_cmp, "06_erreurs_journalieres", "approche1_horaire_vs_approche2_directe_journees_manquantes")
    w.csv(hourly_metrics(hourly, ["framework", "period", "scenario", "method", "hourly_approach"]),
          "07_erreurs_horaires", "metriques_horaires_par_scenario")
    w.csv(hourly_metrics(hourly, ["framework", "period", "method", "hourly_approach", "peak", "weekend"]),
          "07_erreurs_horaires", "metriques_horaires_par_contexte")
    long_cmp = m_family[(m_family["family"] == "longue") & m_family["method"].str.match(r"^(M0|M4|M5|M6|M7|D_|W_)")]
    w.csv(long_cmp, "04_knn", "comparaison_methodes_journalieres_journees_entieres")

    # ------------------------------------------------------------------ 5. fiabilité
    seg_model, seg_tabs = reliability_analysis(weekly, policy_method, "segment", cfg.policy_quantile,
                                               cfg.policy_min_bin_cases, cfg.tolerances)
    ring_model, ring_tabs = reliability_analysis(weekly, policy_method, "ring", cfg.policy_quantile,
                                                 cfg.policy_min_bin_cases, cfg.tolerances)
    for name, t in {**seg_tabs, **ring_tabs}.items():
        w.csv(t, "08_fiabilite", name)
    R.plot_tradeoff(seg_tabs["segment_tradeoff_curves"], cfg.tolerances, w, "compromis_precision_recuperation_troncons",
                    "Tronçons-semaines")
    R.plot_tradeoff(ring_tabs["ring_tradeoff_curves"], cfg.tolerances, w, "compromis_precision_recuperation_cercles",
                    "Cercles-semaines")

    # ------------------------------------------------------------------ 6. politiques
    seg_cls = classify(typo.segment_weeks, seg_model, cfg, "segment")
    ring_cls = classify(typo.ring_weeks, ring_model, cfg, "ring")
    pol = []
    for approach, frame, keysets in (("segment", seg_cls, (["start_year"], ["iso_year"], ["start_year", "direction"])),
                                     ("ring", ring_cls, (["start_year"], ["iso_year"], ["start_year", "direction"]))):
        for keys in keysets:
            s = summarize(frame, keys).assign(approach=approach)
            w.csv(s, "09_semaines_recuperables", f"politiques_{approach}_par_{'_'.join(keys)}")
            if keys == ["start_year"]:
                pol.append(s)
    w.csv(summarize(seg_cls, ["iu_ac", "direction"]), "09_semaines_recuperables", "politiques_segment_par_troncon")
    w.parquet(seg_cls, "politiques_troncons_semaines")
    w.csv(ring_cls, "09_semaines_recuperables", "politiques_cercles_semaines")
    pol_year = pd.concat(pol, ignore_index=True)
    R.plot_usable_share(typo.tables["coverage_verification_by_year"], pol_year, w, "09_semaines_recuperables",
                        "semaines_utilisables_P1_P2_par_annee",
                        tuple(t for t in (0.5, 1.0) if t in cfg.tolerances))

    # ------------------------------------------------------------------ rapport
    _report(w, cfg, selection, rep, policy_method, m_overall, m_family, best, approach_cmp, seg_tabs, ring_tabs,
            pol_year, tim)
    _finish(w, meta | {"selection": selection, "policy_method": policy_method, "representative_methods": rep},
            t_start)
    return 0


def _report(w: R.Writer, cfg, selection, rep, policy_method, m_overall, m_family, best, approach_cmp, seg_tabs,
            ring_tabs, pol_year, tim) -> None:
    keep = ["method", "n", "mae", "rmse", "bias", "median_ae", "p90_ae", "p95_ae", "mean_success_rate", "failure_rate",
            "mae_gain_vs_m0"]
    w.h("2. Campagne de masquage")
    w.p("Mêmes masques pour toutes les méthodes ; vérité = moyenne avant masquage sur les cellules observées ; "
        "cellules non reconstruites traitées comme en M0 (aucune exclusion de cas). Voir `02_masquages/`.")
    w.h("3. Variantes retenues au criblage (2020-2023 uniquement)")
    w.table(pd.DataFrame([selection]).T.reset_index().rename(columns={"index": "parametre", 0: "valeur"}))
    for level in ("segment", "ring"):
        for period in ("dev", "oos"):
            for fw in ("historical", "realtime"):
                f = m_overall[(m_overall["level"] == level) & (m_overall["period"] == period)
                              & (m_overall["framework"] == fw) & (m_overall["scope"] == "all_cases")]
                if f.empty:
                    continue
                w.h(f"4. Erreur hebdomadaire — {level}, {period}, cadre {fw} (tous scénarios, 15 meilleures MAE)", 3)
                w.table(f.sort_values("mae")[keep], max_rows=15)
    w.h("5. Meilleure méthode par scénario (tronçons, cadre historique)")
    b = best[(best["level"] == "segment") & (best["framework"] == "historical")]
    w.table(b[["period", "scenario", "method", "n", "mae", "p90_ae", "mean_success_rate", "mae_gain_vs_m0"]], max_rows=80)
    w.h("6. Journées manquantes : reconstruction horaire puis moyenne (approche 1) ou moyenne directe (approche 2)")
    a = approach_cmp[(approach_cmp["framework"] == "historical") & (approach_cmp["period"] == "dev")]
    w.table(a.sort_values("mae")[["approach", "method", "n", "mae", "rmse", "bias", "p90_ae"]], max_rows=25)
    w.h("7. Fiabilité (méthode de politique : " + policy_method + ")")
    w.table(seg_tabs["segment_indicator_spearman"], max_rows=40)
    w.table(seg_tabs["segment_calibration_binned"], max_rows=40)
    w.h("8. Semaines récupérables par année (P1 / P2 / P3)")
    cols = ["approach", "start_year", "tolerance", "n_unit_weeks", "observee_P1", "recuperable", "trop_incertaine",
            "garde_fou", "semaine_vide", "fermeture", "tronquee_bord_grille", "share_P1", "share_P2", "share_P3_weighted"]
    w.table(pol_year[cols], max_rows=80)
    w.h("9. Temps de calcul (mesuré pendant l'exécution)")
    w.table(tim.sort_values("seconds", ascending=False), max_rows=20)
    w.h("Rappels de méthode et limites")
    w.p("- Paramètres ajustés sur 2020-2023 (masques retirés) ; variantes choisies sur 2020-2023 uniquement ; "
        "2024-2025 sert de contrôle hors échantillon. Toute décision prise après lecture de 2024-2025 fait de ces "
        "années des données de développement.\n"
        "- Cadre temps réel : cas 2024-2025 seulement ; données de la semaine cible et du passé ; pas de données "
        "postérieures à la fin de la semaine (+ `realtime_extra_days`).\n"
        "- Les reconstructions ne servent jamais de vérité ; les moyennes journalières directes sont marquées "
        "`daily_direct` et leurs erreurs horaires `daily_shape_disaggregated`.\n"
        "- Politiques P2/P3 : propositions d'étude, non intégrées au pipeline.")


def _finish(w: R.Writer, meta: dict, t_start: float) -> None:
    meta["elapsed_seconds"] = round(time.perf_counter() - t_start, 1)
    w.json(meta, "00_qualite", "metadonnees_execution")
    p = w.write_markdown()
    from periph.pdf_report import build_pdf_report
    pdf = build_pdf_report(w.root, "Analyse de la reconstruction hebdomadaire")
    log.info("Rapport : %s ; PDF : %s (%d figures, %d pages) (%.1f s)", p, pdf["path"], pdf["n_figures"],
             pdf["n_pages"], meta["elapsed_seconds"])


if __name__ == "__main__":
    sys.exit(main())
