"""Contexte d'une exécution : identifiant, dossier, configuration figée, version du code, journalisation.

Chaque exécution crée `runs_dir/<horodate>_<empreinte config>/` contenant la configuration résolue,
les métadonnées (commit git, état du dépôt, versions), le journal et les sorties propres à l'exécution
(prévisions, métriques, rapport). Les données intermédiaires partagées restent dans `processed_dir`.
"""
from __future__ import annotations

import datetime as dt
import logging
import platform
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from periph.artifacts import ArtifactStore
from periph.config import PROJECT_ROOT, Settings

log = logging.getLogger("periph")


@dataclass
class RunContext:
    settings: Settings
    run_id: str
    run_dir: Path
    processed: ArtifactStore     # données intermédiaires partagées entre exécutions
    outputs: ArtifactStore       # sorties de l'exécution
    force: bool = False


def git_info(root: Path = PROJECT_ROOT) -> dict[str, str | bool]:
    """Commit courant et présence de modifications non commitées (si git est disponible)."""
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": True}


def setup_logging(log_file: Path | None, level: int = logging.INFO) -> None:
    """Journal console + fichier, format horodaté ; idempotent."""
    root = logging.getLogger("periph")
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)
        h.close()
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s : %(message)s", "%H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)
    if log_file is not None:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    root.propagate = False


def start_run(settings: Settings, config_path: Path, overrides: list[str], force: bool = False) -> RunContext:
    """Crée le dossier d'exécution et y fige configuration et métadonnées."""
    cfg_hash = settings.section_fingerprint(*settings.to_dict().keys())[:8]
    run_id = f"{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}_{cfg_hash}"
    run_dir = settings.paths.runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir / "pipeline.log")
    outputs = ArtifactStore(run_dir)
    outputs.write_text("config.yaml", yaml.safe_dump(settings.to_dict(), allow_unicode=True, sort_keys=False))
    outputs.write_json("run_metadata.json", {
        "run_id": run_id, "config_file": str(config_path), "overrides": overrides,
        "started_at": dt.datetime.now().isoformat(timespec="seconds"),
        "git": git_info(), "python": platform.python_version(), "platform": platform.platform(),
        "packages": _versions(["numpy", "pandas", "pyarrow", "yaml"]),
    })
    log.info("Exécution %s -> %s", run_id, run_dir)
    return RunContext(settings, run_id, run_dir, ArtifactStore(settings.paths.processed_dir), outputs, force)


def _versions(names: list[str]) -> dict[str, str]:
    out = {}
    for n in names:
        try:
            out[n] = __import__(n).__version__
        except (ImportError, AttributeError):
            out[n] = "absent"
    return out
