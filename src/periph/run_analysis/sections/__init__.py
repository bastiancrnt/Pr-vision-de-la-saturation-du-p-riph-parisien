"""Registre des familles d'analyse : (clé = sous-dossier de sortie, titre de section, module).

L'ordre du registre est l'ordre du document. L'ordre de calcul diffère (voir `runner.BUILD_ORDER`) : la synthèse
et les conclusions sont rédigées en dernier, à partir des constats des autres sections.
"""
from __future__ import annotations

import importlib

REGISTRY: list[tuple[str, str, str]] = [
    ("00_synthese", "Synthèse générale", "s00_synthese"),
    ("01_qualite_donnees", "Qualité des données", "s01_qualite"),
    ("02_topologie_selection", "Topologie et sélection des tronçons", "s02_topologie"),
    ("03_reconstruction_adaptative", "Reconstruction adaptative", "s03_reconstruction"),
    ("04_ensembles_apprentissage", "Ensembles d'apprentissage", "s04_apprentissage"),
    ("05_prevision_A", "Prévision annuelle initiale A", "s05_prevision_a"),
    ("06_correction_B", "Correction hebdomadaire B", "s06_correction_b"),
    ("07_prevision_C", "Prévision indépendante réajustée C", "s07_prevision_c"),
    ("08_comparaison_ABC", "Comparaison A / B / C", "s08_comparaison"),
    ("09_horizons", "Analyse par horizon", "s09_horizons"),
    ("10_desagregation_journaliere", "Désagrégation journalière", "s10_journalier"),
    ("11_desagregation_horaire", "Désagrégation horaire", "s11_horaire"),
    ("12_spatial", "Analyse spatiale", "s12_spatial"),
    ("13_erreurs", "Analyse approfondie des erreurs", "s13_erreurs"),
    ("14_oracles", "Oracles", "s14_oracles"),
    ("15_coherence_validation", "Cohérence et validation", "s15_coherence"),
    ("16_parametres_reproductibilite", "Paramètres et reproductibilité", "s16_parametres"),
    ("17_conclusions", "Conclusions et perspectives", "s17_conclusions"),
]


def module(name: str):
    return importlib.import_module(f"periph.run_analysis.sections.{name}")
