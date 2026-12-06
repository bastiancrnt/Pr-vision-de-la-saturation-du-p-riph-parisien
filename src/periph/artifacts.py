"""Lecture/écriture des artefacts intermédiaires et empreintes servant au cache des étapes.

Écritures atomiques (fichier temporaire puis renommage) : un artefact est complet ou absent.
Chaque étape écrit un manifeste (`manifests/<étape>.json`) contenant son empreinte : configuration
utilisée, empreintes des entrées et du code. Une étape dont l'empreinte n'a pas changé n'est pas rejouée.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def file_fingerprint(path: Path | None) -> str:
    """Empreinte rapide d'un fichier source (taille + date de modification) ; 'absent' sinon."""
    if path is None or not path.exists():
        return "absent"
    st = path.stat()
    return f"{st.st_size}-{st.st_mtime_ns}"


def code_fingerprint(modules: Iterable[str]) -> str:
    """Hash du code source des modules donnés (une modification invalide le cache)."""
    h = hashlib.sha256()
    for name in sorted(modules):
        mod = importlib.import_module(name)
        h.update(Path(mod.__file__).read_bytes())
    return h.hexdigest()


def combine(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


class ArtifactStore:
    """Artefacts nommés d'un dossier (données intermédiaires partagées ou dossier d'exécution)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def exists(self, name: str) -> bool:
        return (self.root / name).exists()

    @staticmethod
    def _atomic(path: Path, write) -> Path:
        tmp = path.with_name(path.name + ".tmp")
        try:
            write(tmp)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        return path

    def write_parquet(self, name: str, df: pd.DataFrame) -> Path:
        return self._atomic(self.path(name), lambda p: df.to_parquet(p, index=False, compression="zstd"))

    def read_parquet(self, name: str, columns: list[str] | None = None) -> pd.DataFrame:
        return pd.read_parquet(self._require(name), columns=columns)

    def write_csv(self, name: str, df: pd.DataFrame) -> Path:
        return self._atomic(self.path(name), lambda p: df.to_csv(p, index=False, encoding="utf-8-sig"))

    def read_csv(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self._require(name), encoding="utf-8-sig")

    def write_json(self, name: str, obj: Any) -> Path:
        text = json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default)
        return self._atomic(self.path(name), lambda p: p.write_text(text, encoding="utf-8"))

    def read_json(self, name: str) -> Any:
        return json.loads(self._require(name).read_text(encoding="utf-8"))

    def write_npz(self, name: str, **arrays: np.ndarray) -> Path:
        def write(p: Path) -> None:
            with p.open("wb") as f:
                np.savez_compressed(f, **arrays)
        return self._atomic(self.path(name), write)

    def read_npz(self, name: str) -> dict[str, np.ndarray]:
        with np.load(self._require(name), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def write_text(self, name: str, text: str) -> Path:
        return self._atomic(self.path(name), lambda p: p.write_text(text, encoding="utf-8"))

    def _require(self, name: str) -> Path:
        p = self.root / name
        if not p.exists():
            raise FileNotFoundError(f"Artefact manquant : {p} (exécuter l'étape qui le produit)")
        return p


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, Path)):
        return str(obj)
    raise TypeError(f"Type non sérialisable : {type(obj)}")
