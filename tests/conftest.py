"""Jeux de données synthétiques et configuration de test (aucune donnée réelle n'est lue)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from periph.config import DEFAULT_CONFIG_PATH, load_settings

TZ = "Europe/Paris"
N_PER_RING = 6
# Identifiants volontairement non consécutifs dans l'ordre physique.
PI_IDS = [907, 102, 455, 318, 760, 233]
PE_IDS = [5001, 5104, 5020, 5333, 5012, 5207]


def make_arcs() -> pd.DataFrame:
    rows = []
    for prefix, ids in (("PI", PI_IDS), ("PE", PE_IDS)):
        n = len(ids)
        for pos, iu in enumerate(ids):
            rows.append({"iu_ac": str(iu), "libelle": f"{prefix}_S{pos:02d}",
                         "libelle_nd_amont": f"{prefix}_N{pos}", "libelle_nd_aval": f"{prefix}_N{(pos + 1) % n}"})
    rows.append({"iu_ac": "*", "libelle": "", "libelle_nd_amont": "", "libelle_nd_aval": ""})
    rows.append({"iu_ac": "42", "libelle": "Quai_X", "libelle_nd_amont": "A", "libelle_nd_aval": "B"})
    return pd.DataFrame(rows)


def synthetic_k(times_utc: pd.DatetimeIndex, n_seg: int, seed: int = 0) -> np.ndarray:
    """k réaliste : profil journalier + effet tronçon + composante commune persistante + bruit."""
    rng = np.random.default_rng(seed)
    local = times_utc.tz_convert(TZ)
    hour = local.hour.to_numpy()
    weekend = local.day_of_week.to_numpy() >= 5
    base = 12 + 10 * np.exp(-((hour - 8) ** 2) / 6) + 14 * np.exp(-((hour - 18) ** 2) / 5) - 4 * weekend
    common = np.zeros(len(times_utc))
    eps = rng.normal(0, 1.5, len(times_utc))
    for i in range(1, len(common)):
        common[i] = 0.8 * common[i - 1] + eps[i]
    seg = rng.uniform(-3, 3, n_seg)
    k = base[:, None] + seg[None, :] + common[:, None] + rng.normal(0, 0.7, (len(times_utc), n_seg))
    return np.clip(np.round(k, 2), 0, 100)


def make_raw(start: str, end: str, seed: int = 0) -> pd.DataFrame:
    """Lignes sources au format de l'extraction (toutes colonnes texte, t_1h naïf = fin d'heure locale)."""
    times = pd.date_range(pd.Timestamp(start, tz=TZ).tz_convert("UTC"),
                          pd.Timestamp(end, tz=TZ).tz_convert("UTC"), freq="h", inclusive="left")
    ids = PI_IDS + PE_IDS
    labels = [f"PI_S{i:02d}" for i in range(N_PER_RING)] + [f"PE_S{i:02d}" for i in range(N_PER_RING)]
    k = synthetic_k(times, len(ids), seed)
    t_end_local = (times + pd.Timedelta(hours=1)).tz_convert(TZ).tz_localize(None).strftime("%Y-%m-%d %H:%M:%S")
    frames = []
    for j, (iu, lib) in enumerate(zip(ids, labels)):
        frames.append(pd.DataFrame({
            "iu_ac": str(iu), "libelle": lib, "t_1h": t_end_local, "k": [f"{v:.2f}" for v in k[:, j]],
            "q": [f"{v * 50:.0f}" for v in k[:, j]], "etat_barre": "1"}))
    raw = pd.concat(frames, ignore_index=True)
    raw = raw.drop_duplicates(["iu_ac", "t_1h"])  # heure répétée d'octobre : une seule ligne, comme la source
    return raw


def corrupt(raw: pd.DataFrame) -> pd.DataFrame:
    """Ajoute des cas qualité connus (indices fixés pour pouvoir les vérifier)."""
    raw = raw.copy()
    s0 = raw["iu_ac"] == str(PI_IDS[0])
    s1 = raw["iu_ac"] == str(PI_IDS[1])
    s2 = raw["iu_ac"] == str(PE_IDS[2])
    # Fermeture de 5 h, k manquant, k invalide, valeur nulle valide.
    raw.loc[s0 & raw["t_1h"].between("2023-02-10 10:00:00", "2023-02-10 14:00:00"), "etat_barre"] = "2"
    raw.loc[s1 & (raw["t_1h"] == "2023-02-11 09:00:00"), "k"] = None
    raw.loc[s1 & (raw["t_1h"] == "2023-02-11 10:00:00"), "etat_barre"] = "3"
    raw.loc[s1 & (raw["t_1h"] == "2023-02-11 04:00:00"), "k"] = "0.00"
    # Interruption courte (2 h) et longue (5 jours) : lignes absentes.
    raw = raw[~(s2 & raw["t_1h"].isin(["2023-02-15 08:00:00", "2023-02-15 09:00:00"]))]
    s2 = raw["iu_ac"] == str(PE_IDS[2])
    raw = raw[~(s2 & raw["t_1h"].between("2023-03-01 00:00:00", "2023-03-06 00:00:00"))]
    # Doublons identique et contradictoire.
    s0 = raw["iu_ac"] == str(PI_IDS[0])
    dup_same = raw[s0 & (raw["t_1h"] == "2023-02-01 12:00:00")]
    dup_diff = raw[s0 & (raw["t_1h"] == "2023-02-01 13:00:00")].assign(k="99.00")
    # Heure locale inexistante (passage à l'heure d'été le 2023-03-26).
    bad_dst = raw[s0 & (raw["t_1h"] == "2023-03-26 04:00:00")].assign(t_1h="2023-03-26 02:30:00")
    return pd.concat([raw, dup_same, dup_diff, bad_dst], ignore_index=True)


def make_vacations() -> pd.DataFrame:
    rows = [
        ("Vacances d'Hiver", "2023-02-18T00:00:00+01:00", "2023-03-06T00:00:00+01:00"),
        ("Vacances de Printemps", "2023-04-22T00:00:00+02:00", "2023-05-09T00:00:00+02:00"),
        ("Pont de l'Ascension", "2023-05-17T00:00:00+02:00", "2023-05-22T00:00:00+02:00"),
        ("Vacances de Noël", "2022-12-17T00:00:00+01:00", "2023-01-03T00:00:00+01:00"),
    ]
    return pd.DataFrame([{"Description": d, "Population": "-", "Date de début": a, "Date de fin": b,
                          "Académies": "Paris", "Zones": "Zone C", "annee_scolaire": "2022-2023"} for d, a, b in rows])


def build_test_config(tmp: Path) -> dict:
    with DEFAULT_CONFIG_PATH.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    cfg["paths"].update({"raw_observations": str(tmp / "raw.parquet"), "arcs": str(tmp / "arcs.csv"),
                         "vacations": str(tmp / "vacances.csv"), "holidays_reference": None,
                         "backtest_observations": str(tmp / "raw_backtest.parquet"),
                         "processed_dir": str(tmp / "processed"), "runs_dir": str(tmp / "runs")})
    cfg["periods"] = {"development_start": "2023-01-01", "development_end": "2023-05-01",
                      "backtest_start": "2023-05-01", "backtest_end": "2023-06-01", "backtest_enabled": False}
    cfg["splits"] = {"gap_hours": 0, "folds": [
        {"name": "valid_mar", "train_start": "2023-01-01", "train_end": "2023-03-01", "valid_end": "2023-04-01"},
        {"name": "valid_apr", "train_start": "2023-01-01", "train_end": "2023-04-01", "valid_end": "2023-05-01"}]}
    cfg["spatial"]["max_neighbour_distance"] = 2
    cfg["spatial"]["correlation"].update({"min_common_hours": 100, "max_distance": 2})
    cfg["reconstruction"]["min_fit_points"] = 50
    cfg["reconstruction"]["evaluation"].update({"mask_lengths_hours": [1, 3], "masks_per_length": 40})
    cfg["temporal"]["rolling_statistics"] = ["mean", "std", "median"]
    for m in cfg["models"]:
        if m["kind"] == "ridge":
            m["params"]["max_train_rows"] = 20000
    cfg["models"].append({"name": "ridge_by_direction", "kind": "ridge", "grouping": "direction",
                          "params": {"alpha": 1.0}})
    return cfg


@pytest.fixture
def project(tmp_path: Path):
    """Projet synthétique complet sur disque ; renvoie (settings, chemin de la config)."""
    raw = corrupt(make_raw("2022-12-20", "2023-06-01"))
    raw.to_parquet(tmp_path / "raw.parquet", index=False)
    bt = make_raw("2023-05-01", "2023-06-01", seed=1)
    bt.to_parquet(tmp_path / "raw_backtest.parquet", index=False)
    make_arcs().to_csv(tmp_path / "arcs.csv", index=False)
    make_vacations().to_csv(tmp_path / "vacances.csv", index=False)
    cfg = build_test_config(tmp_path)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return load_settings(path), path


@pytest.fixture
def settings(project):
    return project[0]
