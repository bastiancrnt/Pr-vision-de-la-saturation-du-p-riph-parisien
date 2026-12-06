"""00 — Synthèse générale (construite en dernier, à partir des constats des autres sections)."""
from __future__ import annotations

import pandas as pd

from periph.report import style as S
from periph.run_analysis.plots import period_text
from periph.run_analysis.sections.s17_conclusions import findings_text


def build(w) -> None:
    an = w.an
    art, ev, f = an.art, an.ev, an.findings
    exp = art.experiment
    w.p(f"Ce rapport analyse l'exécution `{art.run_id}` : simulation de prévisions hebdomadaires du taux d'occupation k "
        f"du boulevard périphérique ({period_text(an)}), émises chaque semaine comme en conditions réelles. Il est "
        "régénérable à partir du seul dossier d'exécution, sans réentraînement ni recalcul des prévisions.")
    w.heading("Identité de l'analyse")
    w.kv([("exécution", art.run_id), ("configuration", art.meta.get("config_file", "")),
          ("politique de couverture", exp.get("coverage_policy", "")), ("série cible", exp.get("target_series", "")),
          ("années de validation", ", ".join(map(str, ev.years))),
          ("approches spatiales", ", ".join(S.APPROACH_LABEL.get(a, a) for a in ev.approaches)),
          ("tronçons sélectionnés", f.get("n_segments_selected", "")),
          ("émissions simulées", exp.get("issues", "")), ("lignes de prévision", exp.get("forecast_rows", "")),
          ("méthodes A", ", ".join(ev.a_methods)), ("base de B", ev.base_b), ("référence A", ev.ref),
          ("facteur d'appariement", ev.factor_source)],
         "Identité de l'exécution analysée")
    w.heading("Performances globales (maille hebdomadaire)")
    rows = []
    for ap in ev.approaches:
        for s in ("A", "B", "C"):
            b = f.get(f"{s}_best_{ap}")
            if not b:
                continue
            if s == "A":
                rows.append({"approche": S.APPROACH_LABEL.get(ap, ap), "stratégie": "A", "meilleure variante": b[0],
                             "MAE": b[1], "comparaison": f"A {ev.ref}", "MAE comparaison": f.get(f"A_ref_{ap}"),
                             "IC 95 % de l'écart": ""})
            else:
                rows.append({"approche": S.APPROACH_LABEL.get(ap, ap), "stratégie": s, "meilleure variante": b[0],
                             "MAE": b[1], "comparaison": f"A {ev.base_b} (mêmes lignes)", "MAE comparaison": b[2],
                             "IC 95 % de l'écart": f"[{b[3]:+.3f} ; {b[4]:+.3f}]"})
    if rows:
        w.table(pd.DataFrame(rows), "Meilleure variante de chaque stratégie (désignée a posteriori sur les années de "
                "validation, donc optimiste) et sa comparaison de référence", "synthese_performances", index_columns=2)
        w.note("Les MAE de A portent sur toutes les cibles comparables (une prévision par cible) ; celles de B et C sur "
               "les prévisions émises du périmètre commun, comparées à A sur exactement les mêmes lignes. Les deux ne "
               "sont pas directement comparables entre elles : voir la section 8.")
    w.heading("Constats principaux")
    items = findings_text(an)
    if items:
        w.bullets(items)
    else:
        w.unavailable("constats", "aucun résultat de prévision")
    w.heading("Contrôles et anomalies")
    sev = pd.Series([a["severity"] for a in an.anomalies]).value_counts()
    w.p(f"{len(an.anomalies)} anomalie(s), écart(s) ou hypothèse(s) relevés"
        + (" (" + ", ".join(f"{v} « {k} »" for k, v in sev.items()) + ")" if len(sev) else "")
        + " ; liste complète en section 15. Analyses indisponibles : "
        + (str(len(an.unavailable)) + " (voir l'annexe de contrôle d'exhaustivité)." if an.unavailable else "aucune."))
    w.heading("Comment lire ce rapport")
    w.bullets(["Sections 1 à 4 : données, sélection, reconstruction adaptative, ensembles d'apprentissage.",
               "Sections 5 à 9 : prévisions A, B, C, leur comparaison sur des populations identiques et l'effet de "
               "l'horizon.",
               "Sections 10 à 14 : désagrégation journalière et horaire, analyse spatiale, erreurs, oracles.",
               "Sections 15 et 16 : contrôles, anomalies, paramètres et reproductibilité ; section 17 : conclusions.",
               "Toutes les erreurs sont en points de k (taux d'occupation, %), erreur = prévision − réel."])
