"""Construit un calendrier journalier des vacances scolaires (Paris, zone C).

Entrée : data/vacances.csv (séparateur virgule). Sortie : data/calendrier_jour.csv
(UTF-8 avec BOM, séparateur point-virgule), une ligne par date.

Conventions : date de début incluse, date de fin exclue ; date civile locale conservée
(10 premiers caractères de la date ISO, sans conversion UTC). Priorité en cas de
chevauchement : vacances > rentree > pre_vacances > normale. Ponts de l'Ascension exclus.

Usage : python create_calendrier.py [--start 2020-01-01] [--end 2027-12-31]
                                    [--input data/vacances.csv] [--output data/calendrier_jour.csv]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

WINDOW = 7
PRIORITY = {"normale": 0, "pre_vacances": 1, "rentree": 2,
            "vacances_1": 3, "vacances": 3, "vacances_fin": 3}
COLUMNS = ["date", "id_semaine", "mois", "joursemaine", "annee", "ferie", "type_sem_vacances"]


def civil_date(s: pd.Series) -> pd.Series:
    """Date civile locale : partie AAAA-MM-JJ de la chaîne ISO, offset ignoré (pas de conversion)."""
    return pd.to_datetime(s.astype("string").str.strip().str[:10], format="%Y-%m-%d", errors="coerce")


def load_periods(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Périodes retenues, ponts de l'Ascension exclus, périodes sans date de fin."""
    raw = pd.read_csv(path, sep=",", dtype=str, encoding="utf-8-sig")
    raw["debut"] = civil_date(raw["Date de début"])
    raw["fin"] = civil_date(raw["Date de fin"])
    asc = raw["Description"].str.contains("ascension", case=False, na=False)
    incomplete = raw[~asc & (raw["debut"].isna() | raw["fin"].isna())]
    periods = raw[~asc & raw["debut"].notna() & raw["fin"].notna()].reset_index(drop=True)
    return periods, raw[asc], incomplete


def build(start: pd.Timestamp, end: pd.Timestamp, periods: pd.DataFrame,
          incomplete: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Calendrier journalier, nombre de catégories candidates par date, chevauchements entre vacances."""
    dates = pd.date_range(start, end, freq="D")
    cat = pd.Series("normale", index=dates)
    n_candidates = pd.Series(0, index=dates)
    one_day = pd.Timedelta(days=1)

    def assign(d0: pd.Timestamp, d1: pd.Timestamp, label_of) -> None:
        """Applique une catégorie sur [d0, d1) en respectant la priorité."""
        for d in pd.date_range(d0, d1 - one_day, freq="D"):
            if d not in cat.index:
                continue
            lab = label_of(d)
            n_candidates[d] += 1
            if PRIORITY[lab] > PRIORITY[cat[d]]:
                cat[d] = lab

    week = pd.Timedelta(days=WINDOW)

    def first_monday(d: pd.Timestamp) -> pd.Timestamp:
        """Premier lundi >= d (d lui-même si c'est un lundi)."""
        return d + pd.Timedelta(days=(7 - d.weekday()) % 7)

    # Découpage en semaines ISO lundi -> dimanche :
    #   pre_vacances = semaine ISO précédant le premier lundi de vacances (inclut le week-end de départ),
    #   vacances_1 = première semaine ISO, vacances_fin = dernière, vacances = semaines intermédiaires,
    #   rentree = semaine ISO contenant la date de fin (exclue, donc premier jour de reprise).
    for _, p in periods.iterrows():
        deb, fin = p["debut"], p["fin"]
        m1 = first_monday(deb)
        assign(m1 - week, m1, lambda d: "pre_vacances")
        r = fin - pd.Timedelta(days=fin.weekday())
        assign(r, r + week, lambda d: "rentree")

        n_weeks = -(-(fin - m1).days // WINDOW)  # nombre de semaines ISO de vacances (arrondi supérieur)

        def vac(d: pd.Timestamp, m1: pd.Timestamp = m1, n_weeks: int = n_weeks) -> str:
            k = (d - m1).days // WINDOW
            if k == 0:
                return "vacances_1"
            return "vacances_fin" if k == n_weeks - 1 else "vacances"
        if m1 < fin:
            assign(m1, fin, vac)
    for _, p in incomplete.iterrows():  # pas de fin inventée : seule la pré-période est datable
        if pd.notna(p["debut"]):
            m1 = first_monday(p["debut"])
            assign(m1 - week, m1, lambda d: "pre_vacances")

    overlaps = []
    v = periods.sort_values("debut").reset_index(drop=True)
    for i in range(len(v)):
        for j in range(i + 1, len(v)):
            if v.loc[j, "debut"] < v.loc[i, "fin"] and v.loc[i, "debut"] < v.loc[j, "fin"]:
                overlaps.append(f"{v.loc[i, 'Description']} ({v.loc[i, 'debut'].date()} -> {v.loc[i, 'fin'].date()}) "
                                f"/ {v.loc[j, 'Description']} ({v.loc[j, 'debut'].date()} -> {v.loc[j, 'fin'].date()})")

    iso = dates.isocalendar()
    out = pd.DataFrame({
        "date": dates.strftime("%d/%m/%Y"),
        "id_semaine": [f"{y}-W{w:02d}" for y, w in zip(iso["year"], iso["week"])],
        "mois": dates.month,
        "joursemaine": dates.dayofweek + 1,
        "annee": dates.year,
        "ferie": "",
        "type_sem_vacances": cat.to_numpy(),
    })[COLUMNS]
    return out, n_candidates, overlaps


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
    out, n_candidates, overlaps = build(start, end, periods, incomplete)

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
    print("\nEffectifs par catégorie et par année :")
    order = ["normale", "pre_vacances", "vacances_1", "vacances", "vacances_fin", "rentree"]
    tab = pd.crosstab(out["type_sem_vacances"], out["annee"], margins=True, margins_name="total")
    print(tab.reindex([o for o in order if o in tab.index] + ["total"]).to_string())
    print(f"\nDates dupliquées : {int(parsed.duplicated().sum())}")
    full = pd.date_range(parsed.min(), parsed.max(), freq="D") if len(parsed) else []
    print(f"Dates manquantes dans la continuité : {len(pd.DatetimeIndex(full).difference(parsed))}")
    print(f"Dates couvertes par plusieurs périodes candidates (priorité appliquée) : {int((n_candidates > 1).sum())}")
    print(f"Chevauchements entre périodes de vacances : {len(overlaps)}")
    for o in overlaps:
        print(f"   {o}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, sep=";", index=False, encoding="utf-8-sig")
    print(f"\nCSV généré : {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
