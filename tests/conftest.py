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


def synthetic_k(times_utc: pd.DatetimeIndex, n_seg: int, seed: int = 0, annual_amplitude: float = 0.0,
                shift_from: str | None = None, shift_factor: float = 1.0) -> np.ndarray:
    """k réaliste : profil journalier + effet tronçon + composante commune persistante + bruit.

    Options (prévision hebdomadaire) : saisonnalité annuelle multiplicative (creux en août) et rupture de
    niveau multiplicative à partir de `shift_from` (date locale).
    """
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
    if annual_amplitude:
        doy = local.day_of_year.to_numpy()
        season = 1 + annual_amplitude * (np.cos(2 * np.pi * (doy - 30) / 365.25) - 1.5 * np.exp(-((doy - 225) ** 2) / 200))
        k = k * season[:, None]
    if shift_from is not None:
        k = k * np.where(local.tz_localize(None) >= pd.Timestamp(shift_from), shift_factor, 1.0)[:, None]
    return np.clip(np.round(k, 2), 0, 100)


def make_raw(start: str, end: str, seed: int = 0, **seasonal) -> pd.DataFrame:
    """Lignes sources au format de l'extraction (toutes colonnes texte, t_1h naïf = fin d'heure locale)."""
    times = pd.date_range(pd.Timestamp(start, tz=TZ).tz_convert("UTC"),
                          pd.Timestamp(end, tz=TZ).tz_convert("UTC"), freq="h", inclusive="left")
    ids = PI_IDS + PE_IDS
    labels = [f"PI_S{i:02d}" for i in range(N_PER_RING)] + [f"PE_S{i:02d}" for i in range(N_PER_RING)]
    k = synthetic_k(times, len(ids), seed, **seasonal)
    # Comme la source (D16) : t_1h = heure locale murale du début + 1 h (créneau impossible au printemps).
    t_end_local = (times.tz_convert(TZ).tz_localize(None) + pd.Timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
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
    cfg["weekly_forecast"]["enabled"] = False   # 4 mois de données : pas d'année ISO complète à simuler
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


# --------------------------------------------------------------------------- prévision hebdomadaire
WEEKLY_VACATIONS = [
    ("Vacances d'Hiver", "2021-02-13", "2021-03-01"), ("Vacances de Printemps", "2021-04-10", "2021-04-26"),
    ("Vacances d'Été", "2021-07-06", "2021-09-02"), ("Vacances de la Toussaint", "2021-10-23", "2021-11-08"),
    ("Vacances de Noël", "2021-12-18", "2022-01-03"), ("Vacances d'Hiver", "2022-02-19", "2022-03-07"),
    ("Vacances de Printemps", "2022-04-23", "2022-05-09"), ("Vacances d'Été", "2022-07-07", "2022-09-01"),
    ("Vacances de la Toussaint", "2022-10-22", "2022-11-07"), ("Vacances de Noël", "2022-12-17", "2023-01-03"),
    ("Vacances d'Hiver", "2023-02-18", "2023-03-06"), ("Vacances de Printemps", "2023-04-22", "2023-05-09"),
    ("Pont de l'Ascension", "2023-05-17", "2023-05-22"), ("Vacances d'Été", "2023-07-08", "2023-09-04"),
    ("Vacances de la Toussaint", "2023-10-21", "2023-11-06"), ("Vacances de Noël", "2023-12-23", "2024-01-08"),
]


# Trous synthétiques de la politique de couverture adaptative (D23) : (tronçon, début local, fin locale exclue).
WEEKLY_GAPS = {
    "two_full_days": (PI_IDS[1], "2022-03-08", "2022-03-10"),             # 5 journées suffisantes : admissible
    "four_days": (PI_IDS[2], "2022-05-10", "2022-05-14"),                 # 3 journées suffisantes : exclue
    "full_week": (PE_IDS[3], "2022-09-12", "2022-09-19"),                 # semaine vide : exclue
    "day_18h": (PI_IDS[5], "2022-10-04 06:00", "2022-10-04 12:00"),       # 18 h observées : insuffisante
    "day_19h": (PI_IDS[5], "2022-10-05 06:00", "2022-10-05 11:00"),       # 19 h observées : suffisante
    "gap_5h_2023": (PI_IDS[4], "2023-04-04 07:00", "2023-04-04 12:00"),
    "full_day_2023": (PI_IDS[3], "2023-06-01", "2023-06-02"),             # avant la date de perturbation
    "gap_after_cut": (PI_IDS[3], "2023-06-14 07:00", "2023-06-14 12:00"),
}
RING_OUTAGE = ("PE", "2022-06-14 08:00", "2022-06-14 14:00")              # 6 h sans aucun tronçon PE


def add_weekly_gaps(raw: pd.DataFrame) -> pd.DataFrame:
    """Supprime les lignes des trous synthétiques (heure locale de début dans [début, fin))."""
    start_local = pd.to_datetime(raw["t_1h"]) - pd.Timedelta(hours=1)
    drop = np.zeros(len(raw), bool)
    for iu, a, b in WEEKLY_GAPS.values():
        drop |= (raw["iu_ac"] == str(iu)).to_numpy() & ((start_local >= a) & (start_local < b)).to_numpy()
    ring_ids = [str(i) for i in (PE_IDS if RING_OUTAGE[0] == "PE" else PI_IDS)]
    drop |= raw["iu_ac"].isin(ring_ids).to_numpy() & ((start_local >= RING_OUTAGE[1])
                                                       & (start_local < RING_OUTAGE[2])).to_numpy()
    return raw[~drop].reset_index(drop=True)


@pytest.fixture(scope="session")
def weekly_project(tmp_path_factory):
    """Projet synthétique de 3 ans (saisonnalité, rupture de niveau +15 % en mars 2023, trous `WEEKLY_GAPS`),
    année ISO 2023 simulée."""
    tmp = tmp_path_factory.mktemp("weekly")
    raw = add_weekly_gaps(make_raw("2020-12-20", "2024-01-08", annual_amplitude=0.15, shift_from="2023-03-01",
                                   shift_factor=1.15))
    raw.to_parquet(tmp / "raw.parquet", index=False)
    make_arcs().to_csv(tmp / "arcs.csv", index=False)
    pd.DataFrame([{"Description": d, "Population": "-", "Date de début": f"{a}T00:00:00+01:00",
                   "Date de fin": f"{b}T00:00:00+01:00", "Académies": "Paris", "Zones": "Zone C",
                   "annee_scolaire": "-"} for d, a, b in WEEKLY_VACATIONS]).to_csv(tmp / "vacances.csv", index=False)
    cfg = build_test_config(tmp)
    cfg["periods"] = {"development_start": "2021-01-01", "development_end": "2024-01-01",
                      "backtest_start": "2024-01-01", "backtest_end": "2025-01-01", "backtest_enabled": False}
    cfg["splits"] = {"gap_hours": 0, "folds": [
        {"name": "valid_2023", "train_start": "2021-01-01", "train_end": "2023-01-01", "valid_end": "2024-01-01"}]}
    cfg["weekly_forecast"].update({"enabled": True, "validation_years": [2023]})
    path = tmp / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return load_settings(path), path


@pytest.fixture(scope="session")
def weekly_run(weekly_project):
    """Préparation + chaîne hebdomadaire complète (reconstruction adaptative, simulation 2023, rapport)."""
    from periph.pipeline.runner import run_pipeline
    from periph.run_context import start_run
    settings, path = weekly_project
    ctx = start_run(settings, path, [])
    journal = run_pipeline(ctx, ["prepare", "weekly"])
    return ctx, journal
