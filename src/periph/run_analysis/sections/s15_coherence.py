"""15 — Cohérence et validation : contrôles automatiques, reproduction des métriques, provenance, année 2026.

Les contrôles signalent les anomalies sans jamais modifier les modèles ni les données. Les anomalies
détectées dans l'ensemble du rapport sont récapitulées en fin de section.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.report import style as S
from periph.run_analysis.evaluation import forecast_files

TOL = 1e-6


def build(w) -> None:
    an = w.an
    w.p("Chaque contrôle indique son résultat, sa tolérance et, en cas d'échec, une anomalie reportée dans le "
        "récapitulatif. Aucun contrôle ne corrige les résultats.")
    _saved_checks(w)
    _forecast_checks(w)
    _reproduction(w)
    _shapes(w)
    _year_2026(w)
    _issuance(w)
    _provenance(w)


def _saved_checks(w) -> None:
    an = w.an
    w.heading("Contrôles enregistrés par la simulation")
    c = an.art.csv("weekly/coherence_checks.csv")
    if c is None:
        w.unavailable("contrôles de cohérence de la simulation", "weekly/coherence_checks.csv absent")
        return
    c["résultat"] = np.where(c["max_abs_deviation_or_count"].abs() <= TOL, "conforme", "écart")
    w.table(c, "Cohérence des agrégations de prévisions (heure → jour → semaine) enregistrée par la simulation ; "
            f"tolérance {TOL:g}", source="weekly/coherence_checks.csv", formats={"n": "int"}, index_columns=1)
    bad = c[c["résultat"] != "conforme"]
    for r in bad.itertuples():
        an.anomaly("Cohérence", f"contrôle {r.check} ({r.year}, {r.approach}) : écart {r.max_abs_deviation_or_count:g}")


def _forecast_checks(w) -> None:
    an = w.an
    w.heading("Validité des prévisions et respect de l'information disponible")
    tz = an.art.settings.time.source_timezone
    rows = []
    for s in ("A", "B", "C"):
        for ap in an.ev.approaches:
            files = forecast_files(an.art.run_dir, s, ap)
            if not files:
                continue
            f = pd.concat([pd.read_parquet(p, columns=["value", "target_start", "data_cutoff_utc", "issue_time_utc",
                                                       "trained_cutoff_utc", "horizon_weeks", "lead_days",
                                                       "target_iso_year"]) for p in files], ignore_index=True)
            cut = pd.to_datetime(f["data_cutoff_utc"], utc=True).dt.tz_convert(tz).dt.tz_localize(None)
            ts = pd.to_datetime(f["target_start"])
            last_monday = (cut - pd.Timedelta(days=1)).dt.normalize()
            last_monday = last_monday - pd.to_timedelta(last_monday.dt.day_of_week, unit="D")
            exp_h = ((ts - last_monday).dt.days // 7).astype("int64")
            trained = pd.to_datetime(f["trained_cutoff_utc"], utc=True)
            dcut = pd.to_datetime(f["data_cutoff_utc"], utc=True)
            issue = pd.to_datetime(f["issue_time_utc"], utc=True)
            rows.append({
                "stratégie": s, "approach": ap, "fichiers": len(files), "lignes": len(f),
                "valeurs non finies": int((~np.isfinite(f["value"])).sum()),
                "valeurs hors [0 ; 100]": int(((f["value"] < 0) | (f["value"] > 100)).sum()),
                "cibles déjà observées": int((ts < cut).sum()),
                "date limite ≥ émission": int((dcut >= issue).sum()),
                "apprentissage après date limite": int((trained.notna() & (trained > dcut)).sum()),
                "horizon incohérent": int((exp_h != f["horizon_weeks"].astype("int64")).sum()),
                "délai incohérent": int(((ts - cut).dt.days != f["lead_days"]).sum()),
                "années cibles": ", ".join(map(str, sorted(f["target_iso_year"].unique()))),
            })
            del f
    t = pd.DataFrame(rows)
    w.table(t, "Contrôles des prévisions enregistrées (comptes de lignes en défaut ; 0 attendu partout)",
            "controles_previsions", formats={c: "int" for c in t.columns if c not in ("stratégie", "approach",
                                                                                     "années cibles")},
            index_columns=2)
    w.p("« Cibles déjà observées » : semaine cible commençant avant la date limite des données ; « horizon "
        "incohérent » : horizon différent du nombre de semaines entre la semaine contenant la dernière date disponible "
        "et la semaine cible ; « apprentissage après date limite » : modèle entraîné avec des données postérieures à "
        "la date limite (fuite).")
    checks = [c for c in t.columns if c not in ("stratégie", "approach", "fichiers", "lignes", "années cibles")]
    for r in t.to_dict("records"):
        for col in checks:
            if r[col] > 0:
                an.anomaly("Cohérence", f"{col} : {r[col]} ligne(s) ({r['stratégie']}, {r['approach']})", "à corriger")
    w.bullets([f"Unicité de la prévision A : au plus {an.ev.checks.get('a_versions_max', '?')} version par (méthode, "
               "unité, semaine cible) ; la même valeur A est donc comparée à toutes les émissions de B et C.",
               f"Facteur d'appariement : {an.ev.checks.get('factor_source', an.ev.factor_source)}."])
    if an.ev.checks.get("a_versions_max", 1) > 1:
        an.anomaly("Cohérence", "plusieurs versions A pour une même cible", "à corriger")


def _reproduction(w) -> None:
    an, ev = w.an, w.an.ev
    w.heading("Reproduction des métriques enregistrées")
    saved = an.art.csv("weekly/metrics/weekly_overall.csv")
    if saved is None:
        w.unavailable("reproduction des métriques hebdomadaires", "weekly/metrics/weekly_overall.csv absent")
    else:
        rows = []
        t = ev.targets[ev.targets["pair_ok"] & np.isfinite(ev.targets[f"predA_{ev.ref}"])]
        for (y, ap), g in t.groupby(["target_iso_year", "approach"]):
            for m in ev.a_methods:
                e = (g[f"predA_{m}"] - g["actual"]).dropna()
                rows.append({"target_iso_year": y, "approach": ap, "strategy": "A", "method": m, "n_r": len(e),
                             "mae_r": e.abs().mean()})
        for ap in ev.approaches:
            for s in ("B", "C"):
                f = ev.load(ap, s, columns=["method", "tkey", "err"], target_cols=["target_iso_year"])
                if f.empty:
                    continue
                g = f.groupby(["target_iso_year", "method"])["err"].agg(n_r="size", mae_r=lambda x: x.abs().mean())
                rows.append(g.reset_index().assign(approach=ap, strategy=s))
        mine = pd.concat([pd.DataFrame([r]) if isinstance(r, dict) else r for r in rows], ignore_index=True)
        saved = saved[saved["target_iso_year"].astype(str) != "all"].astype({"target_iso_year": int})
        mine["target_iso_year"] = mine["target_iso_year"].astype(int)
        m = saved.merge(mine, on=["target_iso_year", "approach", "strategy", "method"], how="outer", indicator=True)
        m["écart MAE"] = (m["mae"] - m["mae_r"]).abs()
        m["écart n"] = (m["n"] - m["n_r"]).abs()
        summ = m.groupby(["approach", "strategy"]).agg(lignes=("method", "size"),
                                                       hors_jointure=("_merge", lambda x: int((x != "both").sum())),
                                                       écart_mae_max=("écart MAE", "max"),
                                                       écart_n_max=("écart n", "max")).reset_index()
        w.csv(m.drop(columns="_merge"), "reproduction_weekly_overall")
        w.table(summ, "Reproduction de weekly/metrics/weekly_overall.csv à partir des prévisions enregistrées "
                "(écarts absolus maximaux)", formats={"lignes": "int", "hors_jointure": "int"}, index_columns=2,
                source=w.rel(w.dir / "reproduction_weekly_overall.csv"), sources=["weekly/metrics/weekly_overall.csv"])
        ok = (summ["hors_jointure"] == 0).all() and float(summ["écart_mae_max"].max()) < 1e-6
        an.findings["reproduction_weekly"] = ok
        if not ok:
            an.anomaly("Cohérence", "les métriques hebdomadaires recalculées diffèrent de weekly_overall.csv "
                       f"(écart MAE max {summ['écart_mae_max'].max():.2e}) : facteur d'appariement ou périmètre commun "
                       "à vérifier")
    cs = an.art.csv("weekly/metrics/cells.csv")
    if cs is None or an.cells is None:
        w.unavailable("reproduction des métriques des mailles fines", "cells.csv absent ou mailles non recalculées")
        return
    from periph.run_analysis.cells import pooled
    s = an.cells.sums[an.cells.sums["breakdown"] == "overall"]
    mine = pooled(s, ["target_iso_year", "horizon_group", "granularity", "approach", "strategy", "method"])
    cs = cs[cs["breakdown"] == "overall"].astype({"horizon_group": str})
    m = cs.merge(mine, on=["target_iso_year", "horizon_group", "granularity", "approach", "strategy", "method"],
                 how="left", suffixes=("", "_r"))
    m["écart MAE"] = (m["mae"] - m["mae_r"]).abs()
    summ = m.groupby(["granularity", "strategy"]).agg(lignes=("method", "size"),
                                                      non_recalculées=("mae_r", lambda x: int(x.isna().sum())),
                                                      écart_mae_max=("écart MAE", "max"),
                                                      écart_n_max=("n", lambda x: float(
                                                          (x - m.loc[x.index, "n_r"]).abs().max()))).reset_index()
    w.csv(m, "reproduction_cells")
    w.table(summ, "Reproduction de weekly/metrics/cells.csv (ventilation globale) à partir des facteurs de forme "
            "reconstruits", formats={"lignes": "int", "non_recalculées": "int"}, index_columns=2,
            source=w.rel(w.dir / "reproduction_cells.csv"), sources=["weekly/metrics/cells.csv"])
    ok = (summ["non_recalculées"] == 0).all() and float(summ["écart_mae_max"].max()) < 1e-6
    an.findings["reproduction_cells"] = ok
    if not ok:
        an.anomaly("Cohérence", "les métriques des mailles fines recalculées diffèrent de cells.csv (écart MAE max "
                   f"{summ['écart_mae_max'].max():.2e}) : reconstruction des facteurs de forme à vérifier")


def _shapes(w) -> None:
    an = w.an
    w.heading("Fidélité des facteurs de forme reconstruits")
    if an.shapes is None:
        w.unavailable("contrôle des facteurs de forme", "facteurs de forme non reconstruits")
        return
    rows = []
    for y in an.ev.years:
        for ap in an.ev.approaches:
            try:
                rows.append(an.shapes.validate(y, ap))
            except Exception as exc:          # noqa: BLE001 — contrôle signalé, jamais bloquant
                rows.append(pd.DataFrame([{"year": y, "approach": ap, "table": "*", "status": f"erreur : {exc}"}]))
    t = pd.concat(rows, ignore_index=True)
    w.table(t, "Tables de facteurs de forme réajustées pour l'analyse, comparées à celles enregistrées par la "
            "simulation", "fidelite_formes", formats={"n_saved": "int", "n_rebuilt": "int", "rows_only_one_side": "int"},
            index_columns=3)
    bad = t[t["status"] != "identique"]
    an.findings["shapes_identical"] = bad.empty
    if len(bad):
        an.anomaly("Cohérence", f"{len(bad)} table(s) de facteurs de forme reconstruites différentes des tables "
                   "enregistrées : les analyses journalières et horaires de ce rapport sont à interpréter avec prudence")


def _year_2026(w) -> None:
    an = w.an
    w.heading("Présence de l'année 2026 dans les graphiques de couverture")
    ws = an.art.csv("weekly/coverage/week_status_by_year.csv")
    cal = an.art.p_parquet("weekly/calendar_weeks.parquet", columns=["week_start", "iso_year", "iso_week"])
    ud = an.art.p_parquet("weekly/units_daily.parquet", columns=["date"])
    facts = []
    if cal is not None:
        late = cal[cal["iso_year"] >= 2026]
        for r in late.itertuples():
            facts.append(f"semaine ISO {r.iso_week} de {r.iso_year}, débutant le {pd.Timestamp(r.week_start):%Y-%m-%d}")
    lines = []
    if ud is not None:
        dmax = pd.to_datetime(ud["date"]).max()
        n26 = int((pd.to_datetime(ud["date"]) >= pd.Timestamp("2026-01-01")).sum())
        lines.append(f"Dernière date journalière disponible : {dmax:%Y-%m-%d} ; jours postérieurs au 31/12/2025 : {n26}.")
        if n26 > 0:
            an.anomaly("Cohérence", f"{n26} ligne(s) journalière(s) datée(s) de 2026 dans units_daily", "à corriger")
    if ws is not None and "iso_year" in ws:
        r = ws[ws["iso_year"] >= 2026]
        if len(r):
            lines.append("Statuts des semaines 2026 dans la politique de couverture : "
                         + "; ".join(f"{k} = {v}" for k, v in r.drop(columns="iso_year").iloc[0].items()
                                     if pd.notna(v) and v != 0) + ".")
    n_targets_26 = int((an.ev.targets["target_iso_year"] >= 2026).sum())
    lines.append(f"Cibles de prévision en 2026 : {n_targets_26}.")
    w.p("L'année ISO 2026 commence le lundi 29 décembre 2025 : sa semaine 1 contient trois jours de 2025 (29, 30 et 31 "
        "décembre) et quatre jours hors de la période de données. Elle apparaît dans la grille hebdomadaire "
        "comme semaine tronquée au bord de la grille, sans observation de 2026.")
    w.bullets(([f"Semaines ISO ≥ 2026 de la grille : {', '.join(facts)}."] if facts else []) + lines)


def _issuance(w) -> None:
    an = w.an
    w.heading("Calendrier d'émission et disponibilité des données (hypothèse J-1)")
    i = an.art.weekly.issuance
    w.kv({f: getattr(i, f) for f in i.__dataclass_fields__}, "Paramètres d'émission de la simulation")
    lag = i.data_latency_days + (1 if i.hour_local < i.publication_hour_local else 0)
    w.p(f"Avec un délai de {i.data_latency_days} jour(s) et une publication à {i.publication_hour_local} h, une "
        f"émission le jour J à {i.hour_local} h dispose des données jusqu'à J-{lag} "
        "inclus. Cette disponibilité J-1 est une hypothèse de travail (décision D19) : elle n'a pas été vérifiée "
        "sur l'historique réel de publication du portail Paris Data.")
    an.anomaly("Hypothèses", "disponibilité des données à J-1 supposée et non vérifiée (D19)", "hypothèse")


def _provenance(w) -> None:
    an = w.an
    w.heading("Provenance des artefacts partagés")
    p = an.findings.get("provenance")
    if p is None or len(p) == 0:
        w.unavailable("provenance des artefacts", "configuration ou dossier processed illisible")
        return
    w.table(p, "Artefacts de préparation partagés : exécution productrice et compatibilité avec l'exécution analysée",
            "provenance", index_columns=1)
    diff = p[p["status"] == "différente"]
    for r in diff.itertuples():
        sev = "information" if r.legacy else "à examiner"
        an.anomaly("Provenance", f"étape {r.step} produite par l'exécution {r.manifest_run_id} avec une empreinte "
                   f"différente{' (chaîne héritée non utilisée par la politique adaptative)' if r.legacy else ''}", sev)


def anomalies_block(sec, an) -> None:
    """Récapitulatif des anomalies (appelé après toutes les sections)."""
    sec.heading("Récapitulatif des anomalies et hypothèses")
    if not an.anomalies:
        sec.p("Aucune anomalie détectée par les contrôles automatiques.")
        return
    t = pd.DataFrame(an.anomalies)[["section", "severity", "anomaly"]].rename(
        columns={"severity": "gravité", "anomaly": "constat"})
    sec.table(t, "Anomalies méthodologiques, écarts et hypothèses relevés pendant l'analyse (aucune n'a été corrigée "
              "automatiquement)", label="anomalies", index_columns=2)
