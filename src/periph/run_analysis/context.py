"""Accès aux artefacts d'un dossier d'exécution, provenance des artefacts partagés et écriture des sorties.

Aucune donnée n'est recalculée ici : lecture sélective (colonnes) des fichiers de l'exécution et des artefacts
partagés de `processed_dir`, contrôle de leur provenance (empreintes des manifestes), et `SectionWriter` qui
enregistre CSV et PNG dans `analysis/<NN_famille>/` tout en les ajoutant au document.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd

from periph.report.document import Report, Section
from periph.report.style import save as save_fig

log = logging.getLogger(__name__)

ANALYSIS_DIR = "analysis"
# Étapes de préparation dont les artefacts ne servent pas à la politique adaptative (ancienne chaîne horaire D12).
LEGACY_STEPS = {"reconstruction": "reconstruction horaire D12 (k_offline / k_causal) : non utilisée par la politique "
                                  "adaptative ; seule la colonne k_with_reconstructed des agrégations en dépend",
                "reconstruction_evaluation": "évaluation par masquage de la reconstruction horaire D12",
                "datasets": "scénarios horaires (D15), en pause (D18)", "train_evaluate": "scénarios horaires (D18)"}


@dataclass
class RunArtifacts:
    """Dossier d'exécution : configuration figée, métadonnées, artefacts partagés."""

    run_dir: Path
    settings: Any = None                 # periph.config.Settings ou None si la configuration est illisible
    processed: Any = None                # ArtifactStore des artefacts partagés, ou None
    meta: dict = field(default_factory=dict)
    experiment: dict = field(default_factory=dict)
    steps: list = field(default_factory=list)
    config_error: str = ""

    @classmethod
    def open(cls, run_dir: Path | str) -> "RunArtifacts":
        from periph.artifacts import ArtifactStore
        from periph.config import ConfigError, load_settings
        run_dir = Path(run_dir).resolve()
        if not run_dir.is_dir():
            raise FileNotFoundError(f"Dossier d'exécution introuvable : {run_dir}")
        art = cls(run_dir)
        art.meta = _json(run_dir / "run_metadata.json") or {}
        art.experiment = _json(run_dir / "experiment.json") or {}
        art.steps = _json(run_dir / "steps.json") or []
        try:
            art.settings = load_settings(run_dir / "config.yaml")
            pdir = art.settings.paths.processed_dir
            art.processed = ArtifactStore(pdir) if Path(pdir).is_dir() else None
        except (ConfigError, OSError) as exc:
            art.config_error = str(exc)
        return art

    # ------------------------------------------------------------------ lecture
    @property
    def run_id(self) -> str:
        return self.meta.get("run_id", self.run_dir.name)

    def path(self, rel: str) -> Path:
        return self.run_dir / rel

    def exists(self, rel: str) -> bool:
        return (self.run_dir / rel).exists()

    def csv(self, rel: str) -> pd.DataFrame | None:
        p = self.run_dir / rel
        return pd.read_csv(p, encoding="utf-8-sig") if p.is_file() else None

    def json(self, rel: str) -> Any:
        return _json(self.run_dir / rel)

    def parquet(self, rel: str, columns: list[str] | None = None, filters=None) -> pd.DataFrame | None:
        p = self.run_dir / rel
        return pd.read_parquet(p, columns=columns, filters=filters) if p.exists() else None

    def p_exists(self, rel: str) -> bool:
        return self.processed is not None and self.processed.exists(rel)

    def p_csv(self, rel: str) -> pd.DataFrame | None:
        return self.processed.read_csv(rel) if self.p_exists(rel) else None

    def p_json(self, rel: str) -> Any:
        return self.processed.read_json(rel) if self.p_exists(rel) else None

    def p_parquet(self, rel: str, columns: list[str] | None = None, filters=None) -> pd.DataFrame | None:
        if not self.p_exists(rel):
            return None
        return pd.read_parquet(self.processed.path(rel), columns=columns, filters=filters)

    @property
    def weekly(self):
        return self.settings.weekly_forecast if self.settings is not None else None

    def step_entry(self, name: str) -> dict | None:
        return next((e for e in self.steps if e.get("step") == name), None)


def _json(p: Path) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    except (OSError, json.JSONDecodeError):
        return None


def provenance_table(art: RunArtifacts) -> pd.DataFrame:
    """Compatibilité des artefacts partagés avec l'exécution analysée (une ligne par étape de préparation).

    Statuts : `identique` (empreinte du manifeste = empreinte journalisée par l'exécution), `compatible`
    (empreinte recalculée avec la configuration de l'exécution et le code actuel = celle du manifeste),
    `différente` (produit par une autre configuration ou une autre version du code : à ne pas mélanger),
    `absent`. Un manifeste daté après la fin de l'exécution est signalé.
    """
    if art.processed is None or art.settings is None:
        return pd.DataFrame()
    from periph.pipeline.runner import PipelineError, fingerprint, manifest_name
    from periph.pipeline.steps import STEPS
    ctx = SimpleNamespace(settings=art.settings, processed=art.processed)
    run_steps = {e["step"]: e for e in art.steps}
    run_end = max((e.get("finished_at", "") for e in art.steps), default="")
    rows = []
    for name, step in STEPS.items():
        if not step.cacheable:
            continue
        man = art.processed.read_json(manifest_name(name)) if art.processed.exists(manifest_name(name)) else None
        row = {"step": name, "manifest_run_id": None, "manifest_finished_at": None, "status": "absent",
               "detail": "", "legacy": LEGACY_STEPS.get(name, "")}
        if man is None:
            rows.append(row)
            continue
        row.update(manifest_run_id=man.get("run_id"), manifest_finished_at=man.get("finished_at"))
        logged = run_steps.get(name, {}).get("fingerprint")
        try:
            expected = fingerprint(ctx, step)
        except (PipelineError, OSError, KeyError, AttributeError) as exc:
            expected, row["detail"] = None, f"empreinte non recalculable : {exc}"
        if logged and logged == man["fingerprint"]:
            row["status"] = "identique"
            row["detail"] = "empreinte journalisée par l'exécution"
        elif expected == man["fingerprint"]:
            row["status"] = "compatible"
            row["detail"] = "empreinte recalculée (configuration de l'exécution, code actuel)"
        else:
            row["status"] = "différente"
            row["detail"] = row["detail"] or "configuration ou code différents de ceux de l'exécution"
        if run_end and man.get("finished_at", "") > run_end:
            row["detail"] += " ; manifeste postérieur à l'exécution"
        rows.append(row)
    return pd.DataFrame(rows)


class SectionWriter:
    """Sorties d'une famille d'analyse : CSV et PNG dans son sous-dossier, blocs ajoutés au document."""

    def __init__(self, analysis: "Analysis", section: Section, folder: str) -> None:
        self.an = analysis
        self.sec = section
        self.folder = folder
        self.dir = analysis.out / folder

    # ------------------------------------------------------------------ fichiers
    def rel(self, path: Path) -> str:
        return path.relative_to(self.an.art.run_dir).as_posix()

    def csv(self, df: pd.DataFrame, name: str) -> str:
        p = self.dir / f"{name}.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False, encoding="utf-8-sig", float_format="%.6g")
        return self.rel(p)

    def fig(self, fig, name: str, caption: str, label: str = "", legend_rows: int = 0, width: float = 1.0) -> str:
        p = save_fig(fig, self.dir / f"{name}.png", legend_rows=legend_rows)
        rel = self.rel(p)
        self.sec.figure(rel, caption, label=label or name, width=width)
        return rel

    def table(self, df: pd.DataFrame, caption: str, name: str | None = None, **kw) -> str | None:
        """Tableau dans le document ; `name` : aussi enregistré en CSV (copie intégrale de la table affichée)."""
        src = self.csv(df, name) if name else kw.pop("source", None)
        self.sec.table(df, caption, source=src, label=kw.pop("label", name or ""), **kw)
        return src

    def attach(self, name: str) -> None:
        """Déclare un CSV de la section comme source synthétisée par le dernier bloc (contrôle d'exhaustivité)."""
        rel = name if "/" in name else self.rel(self.dir / name)
        self.sec.blocks[-1].meta.setdefault("sources", []).append(rel)

    # ------------------------------------------------------------------ texte (délégation)
    def heading(self, text: str, level: int = 2) -> None:
        self.sec.heading(text, level)

    def p(self, text: str) -> None:
        self.sec.p(text)

    def bullets(self, items: list[str]) -> None:
        self.sec.bullets(items)

    def note(self, text: str) -> None:
        self.sec.note(text)

    def kv(self, pairs, caption: str, **kw) -> None:
        self.sec.kv(pairs, caption, **kw)

    def unavailable(self, what: str, reason: str) -> None:
        self.sec.unavailable(what, reason)
        self.an.unavailable.append((self.sec.title, what, reason))


@dataclass
class Analysis:
    """État partagé d'une analyse : artefacts, dossier de sortie, document, tables communes, constats."""

    art: RunArtifacts
    out: Path
    report: Report
    findings: dict[str, Any] = field(default_factory=dict)     # constats chiffrés réutilisés (synthèse, conclusions)
    anomalies: list[dict] = field(default_factory=list)        # anomalies méthodologiques détectées
    unavailable: list[tuple[str, str, str]] = field(default_factory=list)
    ev: Any = None                                             # tables d'évaluation hebdomadaire (evaluation.py)
    shapes: Any = None                                         # facteurs de forme reconstruits (shapes.py)
    cells: Any = None                                          # métriques journalières / horaires (cells.py)

    @property
    def cache(self) -> Path:
        return self.out / "cache"

    def anomaly(self, section: str, text: str, severity: str = "à examiner") -> None:
        self.anomalies.append({"section": section, "severity": severity, "anomaly": text})
        log.warning("Anomalie (%s) : %s", section, text)
