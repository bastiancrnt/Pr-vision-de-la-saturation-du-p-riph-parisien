"""Construit un calendrier journalier des vacances scolaires (Paris, zone C).

Entrée : data/vacances.csv (séparateur virgule). Sortie : data/calendrier_jour.csv
(UTF-8 avec BOM, séparateur point-virgule), une ligne par date.

Conventions : date de début incluse, date de fin (reprise) exclue ; date civile locale conservée
(10 premiers caractères de la date ISO, sans conversion UTC). Ponts de l'Ascension exclus.

Catégorie `type_sem_vacances` attribuée par semaine ISO entière (lundi -> dimanche, clé année ISO +
n° de semaine ISO), voir DECISIONS.md D8 :
  pre_vacances   = semaine ISO précédant le premier lundi >= date de début ;
  vacances_debut = première semaine ISO de vacances ;
  vacances       = semaines intermédiaires ;
  vacances_fin   = dernière semaine avant la semaine de rentrée (prioritaire si aussi la première) ;
  rentree        = semaine ISO contenant la date de reprise, quel que soit le jour de reprise.
Conflits entre périodes : vacances_fin > vacances_debut > vacances > rentree > pre_vacances > normale.
`est_vacances_effectives` : indicateur journalier, début inclus, reprise exclue, indépendant de la catégorie.
La colonne `ferie` est laissée vide : la renseigner ensuite avec add_feries.py.

Usage : python create_calendrier.py [--start 2020-01-01] [--end 2027-12-31]
                                    [--input data/vacances.csv] [--output data/calendrier_jour.csv]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from periph.features.calendar import (  # noqa: E402  — logique D8 unique, partagée avec le pipeline
    VACATION_CATEGORIES as CATEGORIES,
    load_vacation_periods,
    vacation_week_categories,
)

COLUMNS = ["date", "id_semaine", "mois", "joursemaine", "annee", "ferie", "type_sem_vacances",
           "est_vacances_effectives"]


def load_periods(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Périodes retenues, ponts de l'Ascension exclus, périodes sans date de fin."""
    return load_vacation_periods(path)


def build(start: pd.Timestamp, end: pd.Timestamp, periods: pd.DataFrame,
          incomplete: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Calendrier journalier, conflits d'attribution par semaine ISO, chevauchements entre vacances."""
    dates = pd.date_range(start, end, freq="D")
    cat, effective, conflicts, overlaps = vacation_week_categories(dates, periods, incomplete)
    conflicts = conflicts.rename(columns={"iso_week": "semaine_iso", "candidates": "candidats", "kept": "retenu"})
    iso = dates.isocalendar()
    out = pd.DataFrame({
        "date": dates.strftime("%d/%m/%Y"),
        "id_semaine": [f"{y}-W{w:02d}" for y, w in zip(iso["year"], iso["week"])],
        "mois": dates.month,
        "joursemaine": dates.dayofweek + 1,
        "annee": dates.year,
        "ferie": "",
        "type_sem_vacances": cat,
        "est_vacances_effectives": np.where(effective, "True", "False"),
    })[COLUMNS]
    return out, conflicts, overlaps


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2027-12-31")
    parser.add_argument("--input", type=Path, default=Path("data/vacances.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/calendrier_jour.csv"))
    args = parser.parse_args()
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)

    periods, ascension, incomplete = load_periods(args.input)
    out, conflicts, overlaps = build(start, end, periods, incomplete)

    teachers = periods[periods["Population"].str.contains("enseignant", case=False, na=False)]
    print("Particularité : bornes des périodes concernant les enseignants utilisées provisoirement "
          f"({len(teachers)} période(s)) :")
    for _, p in teachers.iterrows():
        print(f"   {p['Description']} | {p['Population']} | {p['debut'].date()} -> {p['fin'].date()}")
    print(f"Ponts de l'Ascension exclus : {len(ascension)}")
    print(f"Périodes sans date de début ou de fin (aucune fin inventée) : {len(incomplete)}")
    for _, p in incomplete.iterrows():
        print(f"   {p['Description']} | {p['Date de début']} -> {p['Date de fin']}")

    parsed = pd.to_datetime(out["date"], format="%d/%m/%Y")
    print(f"\nDates générées : {len(out):,}")
    print(f"Date minimale : {out['date'].iloc[0] if len(out) else '-'} | "
          f"date maximale : {out['date'].iloc[-1] if len(out) else '-'}")
    iso_year = out["id_semaine"].str[:4].astype(int)
    rows = [c for c in CATEGORIES if c in set(out["type_sem_vacances"])] + ["total"]
    weeks = out.assign(annee_iso=iso_year).drop_duplicates("id_semaine")
    print("\nEffectifs par catégorie et par année ISO (semaines ISO) :")
    print(pd.crosstab(weeks["type_sem_vacances"], weeks["annee_iso"], margins=True, margins_name="total")
          .reindex(rows).fillna(0).astype(int).to_string())
    print("\nEffectifs par catégorie et par année ISO (jours) :")
    print(pd.crosstab(out["type_sem_vacances"], iso_year, margins=True, margins_name="total")
          .reindex(rows).fillna(0).astype(int).to_string())
    unexpected = sorted(set(out["type_sem_vacances"]) - set(CATEGORIES))
    print(f"\nCatégories non autorisées : {unexpected if unexpected else 'aucune'}")
    hetero = out.groupby("id_semaine")["type_sem_vacances"].nunique()
    print(f"Semaines ISO hétérogènes (plusieurs catégories) : {int((hetero > 1).sum())}")
    print(f"Conflits d'attribution entre périodes (priorité appliquée) : {len(conflicts)}")
    if len(conflicts):
        print(conflicts.to_string(index=False))
    eff = out["est_vacances_effectives"] == "True"
    print(f"\nJours de vacances effectives : {int(eff.sum()):,}")
    print(eff.groupby(out["annee"]).sum().rename("jours_vacances_effectives").to_string())
    print(f"\nDates dupliquées : {int(parsed.duplicated().sum())}")
    full = pd.date_range(parsed.min(), parsed.max(), freq="D") if len(parsed) else []
    print(f"Dates manquantes dans la continuité : {len(pd.DatetimeIndex(full).difference(parsed))}")
    print(f"Chevauchements entre périodes de vacances : {len(overlaps)}")
    for o in overlaps:
        print(f"   {o}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, sep=";", index=False, encoding="utf-8-sig")
    print(f"\nCSV généré : {args.output.resolve()}")
    print("Colonne 'ferie' vide : exécuter ensuite add_feries.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
