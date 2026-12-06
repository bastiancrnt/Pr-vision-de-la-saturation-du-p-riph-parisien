"""17 — Conclusions et perspectives, rédigées uniquement à partir des constats chiffrés de l'analyse.

Aucune optimisation n'est lancée ; les pistes sont des propositions à arbitrer (DECISIONS.md).
"""
from __future__ import annotations

import numpy as np

from periph.report import style as S
from periph.run_analysis import stats as st


def findings_text(an) -> list[str]:
    """Constats principaux (réutilisés par la synthèse)."""
    ev, f = an.ev, an.findings
    out = []
    base = ev.base_b
    for ap in ev.approaches:
        lab = S.APPROACH_LABEL.get(ap, ap)
        a_best, a_ref = f.get(f"A_best_{ap}"), f.get(f"A_ref_{ap}")
        if a_best and a_ref is not None:
            out.append(f"**A ({lab})** : la variante annuelle la plus précise a posteriori est `{a_best[0]}` (MAE "
                       f"hebdomadaire {a_best[1]:.3f} point) contre {a_ref:.3f} pour la référence `{ev.ref}`.")
        b = f.get(f"B_best_{ap}")
        if b:
            verdict = ("améliore" if b[4] < 0 else "dégrade" if b[3] > 0 else "ne modifie pas significativement")
            out.append(f"**B ({lab})** : la meilleure correction, `{b[0]}`, {verdict} sa base `{base}` (MAE {b[1]:.3f} "
                       f"contre {b[2]:.3f} sur les mêmes lignes ; {st.ci_text(b[3], b[4])}).")
        c = f.get(f"C_best_{ap}")
        if c:
            verdict = ("meilleure que" if c[4] < 0 else "moins précise que" if c[3] > 0 else "équivalente à")
            out.append(f"**C ({lab})** : `{c[0]}` est {verdict} A `{base}` (MAE {c[1]:.3f} contre {c[2]:.3f} ; "
                       f"{st.ci_text(c[3], c[4])}).")
    d = f.get("decomposition")
    if d is not None and len(d):
        for r in d[d["a posteriori meilleure A"]].itertuples(index=False):
            out.append(f"**Décomposition ({S.APPROACH_LABEL.get(r[0], r[0])})** : face à la meilleure A `{r[2]}`, "
                       f"`{r[1]}` a un écart de MAE de {r[3]:+.3f}, dont {r[4]:+.3f} imputable à la révision et "
                       f"{r[5]:+.3f} à la différence entre modèles initiaux.")
    sb = f.get("segment_better_hourly")
    if sb:
        out.append(f"**Spatial** : à la maille horaire, l'approche tronçon est plus précise que l'approche cercle dans "
                   f"{sb[0]} des {sb[1]} comparaisons (même ensemble de cellules).")
    for ap in ev.approaches:
        o = f.get(f"oracle_hour_{ap}")
        if o:
            out.append(f"**Oracles ({S.APPROACH_LABEL.get(ap, ap)})** : avec le niveau hebdomadaire réel, la MAE horaire "
                       f"serait {o[0]:.3f} ; les prévisions illustrées sont entre {o[2]:.3f} et {o[3]:.3f}.")
    return out


def build(w) -> None:
    an = w.an
    ev, f = an.ev, an.findings
    w.heading("Constats")
    items = findings_text(an)
    if items:
        w.bullets(items)
    else:
        w.unavailable("constats chiffrés", "aucun résultat de prévision disponible")
    w.heading("Fiabilité des résultats")
    rel = []
    if f.get("reproduction_weekly") is not None:
        rel.append("Les métriques hebdomadaires enregistrées par la simulation sont "
                   + ("reproduites à l'identique" if f["reproduction_weekly"] else "**non reproduites** (voir section 15)")
                   + " à partir des prévisions enregistrées.")
    if f.get("shapes_identical") is not None:
        rel.append("Les facteurs de forme reconstruits pour les mailles fines sont "
                   + ("identiques" if f["shapes_identical"] else "**différents** (voir section 15)")
                   + " à ceux enregistrés par la simulation.")
    if f.get("reproduction_cells") is not None:
        rel.append("Les métriques horaires et journalières enregistrées sont "
                   + ("reproduites" if f["reproduction_cells"] else "**non reproduites**") + ".")
    n_an = len(an.anomalies)
    rel.append(f"{n_an} anomalie(s), écart(s) ou hypothèse(s) sont récapitulés en section 15.")
    rel.append("Les meilleures variantes sont désignées a posteriori sur les années de validation : leurs performances "
               "sont optimistes et devront être confirmées sur une période indépendante (2026, réservée au backtest "
               "final, D11).")
    w.bullets(rel)
    w.heading("Limites")
    w.bullets([
        f"Deux années de validation seulement ({', '.join(map(str, ev.years))}) : les écarts entre variantes reposent sur "
        "un nombre limité de semaines cibles ; les intervalles bootstrap par semaine en rendent compte partiellement.",
        "Le réel hebdomadaire n'utilise que les heures observées ; les semaines insuffisamment couvertes sont exclues "
        "de l'évaluation, ce qui peut écarter des semaines atypiques.",
        "La disponibilité des données à J-1 est une hypothèse non vérifiée (D19).",
        "Les comparaisons multiples (nombreuses variantes B) augmentent le risque de retenir une variante par hasard.",
    ])
    w.heading("Perspectives (propositions à arbitrer)")
    props = []
    for ap in ev.approaches:
        b, a_best = f.get(f"B_best_{ap}"), f.get(f"A_best_{ap}")
        if b and a_best and a_best[0] != ev.base_b:
            props.append(f"Approche {S.APPROACH_LABEL.get(ap, ap)} : la base de B (`{ev.base_b}`) n'est pas la variante "
                         f"A la plus précise (`{a_best[0]}`). Évaluer une correction appliquée à `{a_best[0]}` demanderait "
                         "une nouvelle simulation (décision à prendre ; non lancée).")
        if b and b[3] > 0:
            props.append(f"Approche {S.APPROACH_LABEL.get(ap, ap)} : aucune variante B n'améliore sa base ; examiner les "
                         "fenêtres et l'atténuation par horizon avant toute optimisation.")
    props.append("Enregistrer dès la simulation le réel apparié et le facteur d'appariement (`actuals.csv`) pour ne "
                 "plus dépendre de la reconstruction des facteurs de forme dans l'analyse.")
    props.append("Confirmer les choix sur la période de backtest indépendante une fois la configuration figée.")
    w.bullets(props)
