"""Bloc 6 — Synthèse scientifique, alimentée uniquement par les constats chiffrés des blocs 0 à 5 (findings.json).

Pour chacune des douze questions : constats calculés (valeurs relues, jamais saisies à la main), pistes
d'interprétation à examiner (formulées comme hypothèses, sans causalité affirmée) et limites. Les résultats
robustes et incertains sont classés par des critères objectifs (intervalle de confiance excluant 0, q-valeur
BH, cohérence entre séries) ; aucun modèle n'est choisi.
"""
from __future__ import annotations

import math

import pandas as pd

from periph.weekly_stats.writer import FOLDERS, load_findings, load_section

MISSING = "non disponible (bloc non exécuté ou analyse impossible)"

# Question -> constats (bloc, clé, libellé), hypothèses à examiner, limites.
QUESTIONS: list[dict] = [
    {"q": "1. Le niveau annuel du trafic est-il stable ?",
     "facts": [(1, "ring_level_sa", "niveau annuel désaisonnalisé des cercles (k, %)"),
               (1, "ring_yoy_rel_common", "évolution N/N-1 sur semaines communes (relative)"),
               (1, "ring_yoy_ci_excludes_0", "IC de l'évolution N/N-1 excluant 0"),
               (1, "ring_trends", "pentes relatives par fenêtre (IC excluant 0)"),
               (1, "ring_breaks", "ruptures détectées (segmentation binaire)"),
               (1, "segment_yoy_iqr", "dispersion inter-tronçons de l'évolution N/N-1 (écart interquartile)"),
               (1, "level_sensitivity_max_ring", "écart maximal du niveau selon la série (observé / reconstruit)")],
     "hyp": ["Une évolution commune à tous les tronçons évoque un facteur global ; une forte dispersion entre "
             "tronçons évoque des facteurs locaux (travaux, aménagements) : à vérifier avec des sources externes."],
     "lim": ["Six années au plus, dont deux candidates atypiques : une tendance reste mal identifiée.",
             "Le niveau d'une année incomplète dépend du profil saisonnier utilisé pour la désaisonnaliser."]},
    {"q": "2. Les années 2020 et 2021 présentent-elles des comportements atypiques ?",
     "facts": [(1, "atypical_share_level", "part de semaines atypiques (niveau brut)"),
               (1, "atypical_share_shape", "part de semaines atypiques (forme normalisée)"),
               (2, "interyear_corr_atypical_PI", "corrélation médiane des profils impliquant une année atypique, PI"),
               (2, "interyear_corr_atypical_PE", "corrélation médiane des profils impliquant une année atypique, PE"),
               (2, "interyear_corr_PI", "corrélations interannuelles des profils, PI"),
               (2, "interyear_corr_PE", "corrélations interannuelles des profils, PE")],
     "hyp": ["Des écarts concentrés sur des épisodes datés sont compatibles avec des restrictions sanitaires ; "
             "l'attribution exacte n'est pas établie par ces calculs."],
     "lim": ["Le caractère atypique est relatif aux autres années de la même courte période (score robuste)."]},
    {"q": "3. La saisonnalité annuelle est-elle stable après normalisation ?",
     "facts": [(2, "normalization_dispersion", "dispersion relative des profils selon la normalisation"),
               (2, "interyear_corr_PI", "corrélations interannuelles, PI"),
               (2, "interyear_corr_PE", "corrélations interannuelles, PE"),
               (2, "segment_interyear_corr_median", "corrélation interannuelle médiane par tronçon"),
               (2, "amplitude_elasticity", "élasticité de l'amplitude saisonnière au niveau"),
               (2, "smoother_best_oos", "meilleur lissage hors échantillon (désigné a posteriori)"),
               (2, "smoother_raw_oos", "erreur hors échantillon du profil brut")],
     "hyp": ["Si l'amplitude varie proportionnellement au niveau, une normalisation multiplicative est plus adaptée "
             "qu'une normalisation additive."],
     "lim": ["Corrélations calculées sur 52 semaines dépendantes : effectif effectif inférieur à 52.",
             "Meilleur lissage désigné a posteriori sur peu d'années cibles."]},
    {"q": "4. Quelles semaines sont les plus prévisibles ?",
     "facts": [(2, "stable_weeks", "semaines ISO les plus stables (dispersion interannuelle du profil)")],
     "hyp": ["Les semaines ordinaires hors vacances et jours fériés devraient être les plus régulières : à "
             "confronter aux catégories calendaires des semaines listées."],
     "lim": ["Stabilité mesurée sur les profils normalisés, pas sur une erreur de prévision d'un modèle donné."]},
    {"q": "5. Quelles semaines présentent la plus forte variabilité ?",
     "facts": [(2, "variable_weeks", "semaines ISO les plus variables"),
               (2, "variable_weeks_categories", "catégories calendaires fréquentes de ces semaines"),
               (5, "worst_weeks_iso", "semaines ISO des pires erreurs de la référence (cercles)"),
               (5, "worst_weeks_categories", "catégories calendaires des pires semaines")],
     "hyp": ["Une variabilité concentrée sur des semaines dont le calendrier change d'une année à l'autre (fériés "
             "mobiles, vacances décalées) suggère un effet calendaire plutôt qu'un bruit irréductible."],
     "lim": ["Une semaine ISO ne regroupe que quelques années : classement sensible à une année particulière."]},
    {"q": "6. Quelles caractéristiques calendaires semblent apporter une information supplémentaire ?",
     "facts": [(3, "calendar_significant_R2_ring", "modalités significatives après correction BH (référence R2)"),
               (3, "calendar_R4_ring", "contrastes entre années (R4) et IC"),
               (3, "incremental_delta_mae", "gain de MAE hors échantillon (années laissées de côté) par groupe"),
               (3, "calendar_sensitivity_same_sign", "cohérence de signe entre séries (observé / reconstruit)"),
               (5, "bias_significant_modalities", "modalités où la référence A est biaisée (q BH)")],
     "hyp": ["Une caractéristique significative contre plusieurs références et réduisant l'erreur hors échantillon "
             "est un candidat de variable explicative ; les autres restent des pistes."],
     "lim": ["Vacances d'été et saisonnalité estivale sont confondues : leurs effets ne sont pas séparables.",
             "Variables calendaires corrélées entre elles (fériés, ponts, vacances) : effets non additifs."]},
    {"q": "7. Les semaines calendaires similaires sont-elles plus proches que les mêmes semaines ISO ?",
     "facts": [(3, "similarity_delta", "écart de MAE : semaines similaires - même semaine ISO (IC)")],
     "hyp": ["Un écart négatif dont l'IC exclut 0 indique qu'apparier par descripteurs calendaires aide ; un écart "
             "nul indique que le numéro de semaine ISO capte déjà l'essentiel."],
     "lim": ["Pondération des descripteurs fixée par la configuration, non optimisée."]},
    {"q": "8. PI et PE sont-ils assez proches pour mutualiser certains paramètres ?",
     "facts": [(1, "pe_pi_ratio_by_year", "rapport des niveaux PE / PI par année"),
               (2, "pi_pe_profile_corr", "corrélation des profils normalisés PI / PE"),
               (4, "pi_pe_corr", "corrélations hebdomadaires PI / PE selon la transformation"),
               (4, "pe_pi_rel_diff_by_year", "écart relatif moyen PE / PI par année"),
               (5, "pi_pe_error_corr", "corrélation des erreurs A PI / PE")],
     "hyp": ["Des profils normalisés très corrélés avec des niveaux différents suggèrent de partager la forme "
             "saisonnière en gardant des niveaux propres ; à tester par un modèle, non tranché ici."],
     "lim": ["Corrélation élevée n'implique pas des erreurs de prévision identiques."]},
    {"q": "9. Les tronçons présentent-ils des structures saisonnières communes ?",
     "facts": [(2, "segment_profile_corr", "corrélation des profils entre tronçons (médiane, 10e centile)"),
               (4, "segment_profile_corr_with_ring", "corrélation médiane profil tronçon / cercle"),
               (4, "segment_resid_corr_with_ring", "corrélation médiane résidu tronçon / cercle"),
               (4, "pair_corr_PI", "corrélations entre tronçons PI par transformation et distance"),
               (4, "pair_corr_PE", "corrélations entre tronçons PE par transformation et distance"),
               (4, "resid_matrix_stability_median", "stabilité des matrices de corrélation résiduelle entre années"),
               (4, "clustering_best", "partitions de meilleure silhouette (a posteriori) et stabilité (ARI)"),
               (4, "segment_flags", "nombre de tronçons repérés par indicateur")],
     "hyp": ["Une corrélation résiduelle qui décroît avec la distance suggère des effets locaux partagés entre "
             "voisins ; une partition stable suggère des groupes de tronçons mutualisables."],
     "lim": ["Dépendance spatiale : les paires de tronçons ne sont pas indépendantes.",
             "Les groupes sont exploratoires ; aucun nombre de groupes n'est retenu."]},
    {"q": "10. Les résidus des références contiennent-ils encore une structure exploitable ?",
     "facts": [(5, "oos_years", "années cibles hors échantillon disponibles"),
               (5, "oos_mae", "MAE hors échantillon par méthode"),
               (5, "oos_bias", "biais hors échantillon par méthode"),
               (5, "oos_mae_diff_significant", "écarts de MAE à la référence significatifs (q BH)"),
               (5, "acf_lag1_ref", "autocorrélation des erreurs à 1 semaine (référence)"),
               (5, "ljung_box_share", "part des séries d'erreurs autocorrélées (Ljung-Box, BH)"),
               (5, "bias_persistence", "persistance du biais (avant / pendant l'année)"),
               (5, "segment_error_corr", "corrélation des erreurs entre tronçons et avec le cercle"),
               (5, "kinds_mae", "MAE selon le type d'évaluation (descriptif / hors échantillon)")],
     "hyp": ["Des erreurs autocorrélées ou un biais persistant en cours d'année sont exploitables par une correction "
             "hebdomadaire ; un biais persistant d'une année à l'autre, par une information disponible à l'émission."],
     "lim": ["Erreurs de l'exécution limitées aux années de validation ; réestimations exploratoires non appariées."]},
]


def _fmt(v, depth: int = 0) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "oui" if v else "non"
    if isinstance(v, (int,)):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            return "—"
        return f"{v:.3g}" if abs(v) < 1000 else f"{v:,.0f}".replace(",", " ")
    if isinstance(v, dict):
        if depth > 1:
            return "{…}"
        return "; ".join(f"{k} = {_fmt(x, depth + 1)}" for k, x in v.items())
    if isinstance(v, (list, tuple)):
        return ", ".join(_fmt(x, depth + 1) for x in v) if v else "aucun"
    return str(v)


def _clip(s: str, n: int = 420) -> str:
    return s if len(s) <= n else s[:n - 1] + "…"


def _ci_excludes_zero(ic) -> bool | None:
    if not isinstance(ic, (list, tuple)) or len(ic) != 2 or any(x is None for x in ic):
        return None
    return bool(ic[0] > 0 or ic[1] < 0)


def robustness(F: dict[int, dict]) -> pd.DataFrame:
    """Classement objectif des résultats testés : robuste si l'IC exclut 0 / q BH sous le seuil, sinon incertain."""
    rows = []

    def add(src, item, crit, ok):
        if ok is None:
            return
        rows.append({"bloc": src, "résultat": item, "critère": crit, "statut": "robuste" if ok else "incertain"})

    for k, v in (F[1].get("ring_yoy_ci_excludes_0") or {}).items():
        add(1, f"évolution N/N-1 du niveau {k}", "IC bootstrap excluant 0", bool(v))
    for k, v in (F[1].get("ring_trends") or {}).items():
        if isinstance(v, dict):
            add(1, f"tendance {k}", "IC de la pente excluant 0", v.get("ci_excludes_0"))
    for k, v in (F[3].get("calendar_R4_ring") or {}).items():
        if isinstance(v, dict):
            add(3, f"contraste calendaire entre années {k}", "IC excluant 0", _ci_excludes_zero(v.get("ic")))
    for key in ("incremental_delta_mae", "similarity_delta"):
        for k, v in (F[3].get(key) or {}).items():
            if isinstance(v, dict):
                lab = "gain d'information calendaire" if key == "incremental_delta_mae" else "similarité calendaire"
                add(3, f"{lab} {k}", "IC de l'écart de MAE excluant 0", _ci_excludes_zero(v.get("ic")))
    for k, v in (F[3].get("calendar_sensitivity_same_sign") or {}).items():
        if isinstance(v, (int, float)) and v is not None:
            rows.append({"bloc": 3, "résultat": f"effets calendaires de même signe entre séries {k}",
                         "critère": "part de modalités de même signe", "statut": _fmt(float(v))})
    sig = F[5].get("oos_mae_diff_significant")
    if isinstance(sig, list):
        for s in sig:
            rows.append({"bloc": 5, "résultat": f"écart de MAE à la référence {s}", "critère": "q BH sous le seuil",
                         "statut": "robuste"})
    for s in F[5].get("bias_significant_modalities") or []:
        rows.append({"bloc": 5, "résultat": f"biais de la référence {s}", "critère": "q BH sous le seuil",
                     "statut": "robuste"})
    return pd.DataFrame(rows, columns=["bloc", "résultat", "critère", "statut"])


def build(w, panel=None) -> None:
    root = w.root
    F = {n: load_findings(root, n) for n in range(6)}
    status = []
    for n in range(6):
        sec = load_section(root, n)
        status.append({"bloc": n, "dossier": FOLDERS[n], "état": "non exécuté" if sec is None else sec.status,
                       "constats": len(F[n]), "message": "" if sec is None else (sec.message or "")[:200]})
    w.p("Cette synthèse relit les constats chiffrés enregistrés par les blocs 0 à 5 (fichiers findings.json) ; "
        "elle ne recalcule rien et ne choisit aucun modèle. Pour chaque question : constats calculés, pistes "
        "d'interprétation formulées comme hypothèses à examiner, et limites.")
    w.table(pd.DataFrame(status), "État des blocs au moment de la synthèse", "etat_des_blocs", index_columns=2)
    allrows = []
    for item in QUESTIONS:
        w.heading(item["q"])
        facts = []
        for b, key, lab in item["facts"]:
            v = F[b].get(key)
            facts.append({"bloc": b, "constat": lab, "valeur": _clip(_fmt(v)) if v is not None else MISSING})
            allrows.append({"question": item["q"], "bloc": b, "clé": key, "constat": lab,
                            "valeur": _fmt(v) if v is not None else MISSING})
        w.table(pd.DataFrame(facts), f"Constats calculés — question {item['q'].split('.')[0]}", max_rows=None)
        w.p("Hypothèses à examiner : " + " ".join(item["hyp"]))
        w.p("Limites : " + " ".join(item["lim"]))
    w.csv(pd.DataFrame(allrows), "constats_par_question", "valeurs complètes des constats utilisés pour chaque question")
    rob = robustness(F)
    w.heading("11. Quels résultats sont robustes ?")
    w.p("Un résultat est qualifié de robuste lorsque son intervalle de confiance par bootstrap en blocs exclut 0 ou "
        "que sa q-valeur de Benjamini-Hochberg est sous le seuil ; ce critère ne garantit ni l'absence de biais "
        "de sélection (meilleures variantes désignées a posteriori) ni la stabilité hors de la période 2020-2025.")
    r = rob[rob["statut"] == "robuste"]
    w.table(r, "Résultats satisfaisant les critères de robustesse", "resultats_robustes", max_rows=60)
    w.heading("12. Quels résultats restent incertains ?")
    u = rob[rob["statut"] != "robuste"]
    w.table(u, "Résultats ne satisfaisant pas les critères (ou mesurés sans test)", "resultats_incertains", max_rows=60)
    w.bullets([
        "Six années au plus (2020-2025), dont 2020 et 2021 potentiellement atypiques : les conclusions sur la "
        "stabilité interannuelle reposent sur très peu de répétitions.",
        "Erreurs hors échantillon de l'exécution limitées aux années de validation.",
        "Résultats sensibles à la reconstruction : comparer les variantes « observations réelles » des blocs 1 et 3.",
        "Variables calendaires corrélées entre elles et avec la saisonnalité (été, Noël).",
        "Dépendances temporelle (semaines successives) et spatiale (tronçons voisins) : les IC en tiennent compte "
        "par blocs de semaines, les tests restent approximatifs.",
        "Comparaisons multiples : q-valeurs BH par famille ; les meilleures variantes sont désignées a posteriori."])
    w.find("robust_count", int((rob["statut"] == "robuste").sum()))
    w.find("uncertain_count", int((rob["statut"] != "robuste").sum()))
    w.methods(["Synthèse générée automatiquement à partir des findings.json des blocs ; aucune valeur saisie à la "
               "main ; aucun choix de modèle.",
               "Statut « robuste » : IC excluant 0 ou q BH sous le seuil configuré ; « incertain » : sinon."])
