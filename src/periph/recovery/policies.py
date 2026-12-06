"""Politiques d'acceptation des semaines (section 12) : étude uniquement, rien n'est intégré au pipeline.

- P1 : règle actuelle (couverture temporelle >= 0,90 selon les définitions du pipeline) ;
- P2 : semaines non P1 acceptées si l'erreur hebdomadaire prévue (quantile `policy_quantile` des erreurs de
  masquage de la classe de la semaine, méthode adaptative) <= tolérance, sous garde-fous ;
- P3 : comme P2 avec la plus grande tolérance étudiée, mais avec un poids d'entraînement
  w = clip(tolérance_ref / erreur prévue, poids_min, 1) ; publié en « semaines équivalentes ».
Garde-fous (jamais de reconstruction de semaines entières ni de fermetures) : semaine tronquée par le bord
de la grille, semaine sans observation, fermeture (option), couverture brute < minimum, journées entières
manquantes > maximum.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from periph.recovery.config import RecoveryConfig
from periph.recovery.reliability import BinnedErrorModel

CLASSES = ["observee_P1", "recuperable", "trop_incertaine", "garde_fou", "semaine_vide", "fermeture",
           "tronquee_bord_grille"]


def classify(units: pd.DataFrame, model: BinnedErrorModel, cfg: RecoveryConfig, level: str) -> pd.DataFrame:
    """Une ligne par (unité-semaine, tolérance) : classe P2, poids P3, erreur prévue."""
    u = units.copy()
    pred, used = model.predict(u)
    u["predicted_abs_error"] = pred
    u["bin_level_used"] = used
    if level == "segment":
        empty = u["n_observed"] == 0
        has_closure = u["n_closed_h"] > 0 if "n_closed_h" in u else pd.Series(False, index=u.index)
        closure = has_closure & (not cfg.policy_allow_closure_weeks)
        guard = (u["coverage"] < cfg.policy_min_coverage) | (u["n_full_missing_days"] > cfg.policy_max_full_days)
    else:
        empty = u["cell_coverage"] == 0
        closure = pd.Series(False, index=u.index)
        guard = u["cell_coverage"] < cfg.policy_min_coverage
    frames = []
    for tol in cfg.tolerances:
        cls = np.select([u["p1_usable"], u["truncated"], empty, closure, guard, u["predicted_abs_error"] <= tol],
                        ["observee_P1", "tronquee_bord_grille", "semaine_vide", "fermeture", "garde_fou", "recuperable"],
                        default="trop_incertaine")
        frames.append(u.assign(tolerance=tol, p2_class=cls))
    out = pd.concat(frames, ignore_index=True)
    tmax = max(cfg.tolerances)
    p3_ok = out["p2_class"].isin(["recuperable", "trop_incertaine"]) & (out["predicted_abs_error"] <= tmax)
    w = np.clip(cfg.p3_reference_tolerance / out["predicted_abs_error"].clip(lower=1e-6), cfg.p3_min_weight, 1.0)
    out["p3_weight"] = np.where(out["p2_class"] == "observee_P1", 1.0, np.where(p3_ok, w, 0.0))
    return out


def summarize(classified: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Effectifs et parts par classe ; parts utilisables P1, P2 et poids P3 équivalent."""
    g = classified.groupby(by + ["tolerance"])
    n = g.size().rename("n_unit_weeks")
    counts = classified.groupby(by + ["tolerance", "p2_class"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=CLASSES, fill_value=0)
    out = pd.concat([n, counts], axis=1)
    out["share_P1"] = out["observee_P1"] / out["n_unit_weeks"]
    out["share_P2"] = (out["observee_P1"] + out["recuperable"]) / out["n_unit_weeks"]
    out["share_P3_weighted"] = g["p3_weight"].sum() / out["n_unit_weeks"]
    out["n_P3_nonzero_weight"] = g["p3_weight"].apply(lambda s: int((s > 0).sum()))
    return out.reset_index()
