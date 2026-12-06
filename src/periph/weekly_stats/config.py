"""Configuration de la campagne : YAML (valeurs par défaut explicites) + surcharges `--set section.cle=valeur`."""
from __future__ import annotations

import copy
import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from periph.config import PROJECT_ROOT

DEFAULT_PATH = PROJECT_ROOT / "configs" / "analyse_statistique_hebdomadaire.yaml"
BLOCK_NAMES = {0: "qualité et périmètre", 1: "évolution structurelle", 2: "saisonnalité", 3: "calendrier",
               4: "structure spatiale", 5: "résidus et prévisibilité", 6: "synthèse"}


class CampaignConfigError(ValueError):
    pass


def _ns(obj: Any) -> Any:
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_ns(v) for v in obj]
    return obj


def parse_override(item: str) -> tuple[str, Any]:
    if "=" not in item:
        raise CampaignConfigError(f"surcharge invalide (attendu cle=valeur) : {item}")
    key, raw = item.split("=", 1)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = yaml.safe_load(raw)
    return key.strip(), value


def _set(d: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    cur = d
    for p in parts[:-1]:
        if p not in cur or not isinstance(cur[p], dict):
            raise CampaignConfigError(f"clé de configuration inconnue : {dotted}")
        cur = cur[p]
    if parts[-1] not in cur:
        raise CampaignConfigError(f"clé de configuration inconnue : {dotted}")
    cur[parts[-1]] = value


class CampaignConfig:
    """Configuration lue (dictionnaire brut `raw` + accès par attributs)."""

    def __init__(self, raw: dict, path: Path) -> None:
        self.raw = raw
        self.path = path
        ns = _ns(copy.deepcopy(raw))
        for k, v in vars(ns).items():
            setattr(self, k, v)
        self.run_dir = (PROJECT_ROOT / raw["run_dir"]).resolve() if not Path(raw["run_dir"]).is_absolute() \
            else Path(raw["run_dir"])
        self.output_dir = (PROJECT_ROOT / raw["output_dir"]).resolve() if not Path(raw["output_dir"]).is_absolute() \
            else Path(raw["output_dir"])
        self.validate()

    # ------------------------------------------------------------------ dérivés
    @property
    def years(self) -> list[int]:
        return [int(y) for y in self.period.years if int(y) not in set(self.period.exclude_years)]

    @property
    def comparison_years(self) -> list[int]:
        return [int(y) for y in self.period.comparison_years if int(y) in self.years]

    @property
    def max_date(self) -> dt.date:
        d = self.period.max_date
        return d if isinstance(d, dt.date) else dt.date.fromisoformat(str(d))

    def profile_years(self) -> list[int]:
        return self.comparison_years if self.normalization.profile_years == "comparison" else self.years

    def period_sets(self) -> dict[str, list[int]]:
        """Périodes comparées : historique complet et sous-période comparative."""
        a, c = self.years, self.comparison_years
        return {f"{min(a)}-{max(a)}": a, f"{min(c)}-{max(c)}": c} if c and a else {"toutes": a}

    def validate(self) -> None:
        if max(self.years) >= 2026 or self.max_date >= dt.date(2026, 1, 1):
            raise CampaignConfigError("2026 est réservé au backtest final (D11) : années et max_date doivent précéder 2026")
        if not self.comparison_years:
            raise CampaignConfigError("aucune année comparative dans period.years")
        if self.data.main_series not in ("adaptive", "observed_strict", "observed_complete_only"):
            raise CampaignConfigError(f"data.main_series inconnu : {self.data.main_series}")
        if self.normalization.main not in self.normalization.methods:
            raise CampaignConfigError("normalization.main doit figurer dans normalization.methods")
        bad = [b for b in self.blocks if int(b) not in BLOCK_NAMES]
        if bad:
            raise CampaignConfigError(f"blocs inconnus : {bad}")
        for y in self.seasonality.oos_target_years:
            if int(y) not in self.years:
                raise CampaignConfigError(f"seasonality.oos_target_years : {y} hors de period.years")

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self.raw, default=str))


def load_config(path: Path | str | None = None, overrides: list[str] | None = None,
                blocks: list[int] | None = None) -> CampaignConfig:
    path = Path(path) if path else DEFAULT_PATH
    if not path.is_file():
        raise CampaignConfigError(f"configuration introuvable : {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    for item in overrides or []:
        _set(raw, *parse_override(item))
    if blocks is not None:
        raw["blocks"] = sorted(set(int(b) for b in blocks))
    return CampaignConfig(raw, path)
