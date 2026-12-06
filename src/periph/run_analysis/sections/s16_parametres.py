"""16 — Paramètres et reproductibilité : identité de l'exécution, versions, étapes, configuration par famille.

La configuration est lue dans `config.yaml` figé du dossier d'exécution (jamais dans la configuration courante).
Les sections de configuration héritées (chaîne horaire D12 / D15, en pause depuis D18) sont présentées à part :
elles ne pilotent pas la simulation hebdomadaire analysée.
"""
from __future__ import annotations

import dataclasses
import json

import pandas as pd

FAMILIES = [
    ("Données et périmètre", ["project", "paths", "time", "periods", "perimeter", "quality", "topology", "selection",
                              "gaps", "calendar"], False),
    ("Prévision hebdomadaire : général", ["weekly_forecast.enabled", "weekly_forecast.validation_years",
                                          "weekly_forecast.history_start", "weekly_forecast.spatial_approaches",
                                          "weekly_forecast.coverage_policy", "weekly_forecast.target_series",
                                          "weekly_forecast.min_history_weeks"], False),
    ("Couverture et politique adaptative", ["weekly_forecast.coverage", "weekly_forecast.adaptive_coverage"], False),
    ("Reconstruction adaptative", ["weekly_forecast.adaptive_reconstruction"], False),
    ("Fiabilité, pondération et usage", ["weekly_forecast.reliability", "weekly_forecast.usage"], False),
    ("Émission", ["weekly_forecast.issuance"], False),
    ("Stratégie A (prévision annuelle)", ["weekly_forecast.annual"], False),
    ("Stratégie B (correction)", ["weekly_forecast.correction"], False),
    ("Stratégie C (réajustement)", ["weekly_forecast.rolling"], False),
    ("Désagrégation et évaluation", ["weekly_forecast.disaggregation", "weekly_forecast.evaluation", "evaluation"],
     False),
    ("Hérité : reconstruction horaire D12, analyses spatiales et temporelles", ["reconstruction", "spatial", "temporal"],
     True),
    ("Hérité : scénarios horaires D15 (en pause, D18)", ["scenarios", "splits", "dataset", "models", "training"], True),
]


def _flatten(obj, prefix: str = "") -> list[tuple[str, str]]:
    if dataclasses.is_dataclass(obj):
        obj = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        out = []
        for k, v in obj.items():
            out += _flatten(v, f"{prefix}.{k}" if prefix else str(k))
        return out
    if isinstance(obj, (list, tuple)) and obj and (dataclasses.is_dataclass(obj[0]) or isinstance(obj[0], dict)):
        out = []
        for i, v in enumerate(obj):
            name = getattr(v, "name", None) or (v.get("name") if isinstance(v, dict) else None) or str(i)
            out += _flatten(v, f"{prefix}[{name}]")
        return out
    if isinstance(obj, (list, tuple)):
        return [(prefix, ", ".join(map(str, obj)) if obj else "[]")]
    return [(prefix, "" if obj is None else str(obj))]


def _get(settings, path: str):
    obj = settings
    for p in path.split("."):
        obj = getattr(obj, p)
    return obj


def build(w) -> None:
    an = w.an
    art = an.art
    meta, exp = art.meta, art.experiment
    w.heading("Identité de l'exécution")
    git = meta.get("git", {})
    w.kv([("identifiant d'exécution", art.run_id), ("fichier de configuration", meta.get("config_file", "")),
          ("surcharges", ", ".join(meta.get("overrides", [])) or "aucune"),
          ("empreinte de configuration", exp.get("config_fingerprint", "")),
          ("version de la configuration hebdomadaire", exp.get("weekly_config_version", "")),
          ("version du code (empreinte des modules)", exp.get("code_version", "")),
          ("version des données", exp.get("data_version", "")),
          ("commit git", git.get("commit", exp.get("git_commit", ""))),
          ("arbre git modifié (dirty)", git.get("dirty", exp.get("git_dirty", ""))),
          ("début", meta.get("started_at", "")), ("fin", exp.get("finished_at", "")),
          ("Python", meta.get("python", "")), ("plateforme", meta.get("platform", ""))],
         "Identité et versions de l'exécution analysée", source="run_metadata.json")
    if git.get("dirty", exp.get("git_dirty")):
        an.anomaly("Reproductibilité", "exécution lancée avec un arbre git modifié (dirty) : le commit seul ne suffit "
                   "pas à reproduire le code ; l'empreinte `code_version` identifie les modules effectivement utilisés",
                   "information")
    pk = meta.get("packages", {})
    if pk:
        w.table(pd.DataFrame({"paquet": list(pk), "version": list(pk.values())}), "Versions des dépendances "
                "enregistrées", index_columns=1, source="run_metadata.json")
    w.heading("Étapes exécutées et réutilisées")
    if art.steps:
        st = pd.DataFrame(art.steps)
        st["résumé"] = st["summary"].map(lambda s: "; ".join(f"{k}: {v}" for k, v in (s or {}).items())[:160]
                                         if isinstance(s, dict) else str(s or ""))
        st["fingerprint"] = st["fingerprint"].astype(str).str[:12]
        w.table(st[["step", "status", "seconds", "fingerprint", "run_id", "finished_at", "résumé"]],
                "Étapes du pipeline : exécutée (`ran`) ou réutilisée depuis le cache (`cached`, run_id = exécution "
                "productrice)", formats={"seconds": "f1"}, index_columns=1, source="steps.json")
        total = float(st["seconds"].fillna(0).sum())
        w.p(f"Durée cumulée des étapes : {total:.0f} s ; simulation hebdomadaire : "
            f"{exp.get('simulation_seconds', float('nan')):.0f} s.")
    w.heading("Paramètres par famille")
    w.p("Paramètres lus dans `config.yaml` de l'exécution. Les familles marquées « hérité » appartiennent à la chaîne "
        "horaire (reconstruction D12, scénarios D15 en pause depuis D18) : elles figurent dans la configuration mais "
        "ne pilotent pas la simulation hebdomadaire.")
    s = art.settings
    if s is None:
        w.unavailable("paramètres par famille", f"configuration illisible : {art.config_error}")
        return
    all_rows = []
    for title, paths, legacy in FAMILIES:
        rows = []
        for p in paths:
            try:
                rows += _flatten(_get(s, p), p)
            except AttributeError:
                rows.append((p, "(absent de la configuration)"))
        if not rows:
            continue
        df = pd.DataFrame(rows, columns=["paramètre", "valeur"])
        all_rows.append(df.assign(famille=title, hérité=legacy))
        w.heading(title + (" — hérité, inactif pour la simulation hebdomadaire" if legacy else ""), 3)
        w.table(df, f"Paramètres : {title.lower()}", index_columns=1, source="config.yaml")
    w.csv(pd.concat(all_rows, ignore_index=True), "parametres")
    w.attach("parametres.csv")
    extra = {k: v for k, v in exp.items() if k != "config" and not isinstance(v, (dict, list))}
    w.heading("Indicateurs enregistrés en fin d'exécution")
    w.kv(list(extra.items()), "Indicateurs de experiment.json (hors configuration)", source="experiment.json")
    w.note("Reproduction : relancer la même commande avec le même fichier de configuration sur le même commit et la "
           "même version des données ; l'empreinte de configuration et `code_version` doivent être identiques.")
