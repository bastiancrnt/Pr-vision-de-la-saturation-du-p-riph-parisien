"""Renseigne la colonne `ferie` (True/False) de data/calendrier_jour.csv à partir des jours fériés.

Usage : python add_feries.py [--feries data/jours_feries_france_2020_2028.csv]
                             [--calendrier data/calendrier_jour.csv]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--feries", type=Path, default=Path("data/jours_feries_france_2020_2028.csv"))
    parser.add_argument("--calendrier", type=Path, default=Path("data/calendrier_jour.csv"))
    args = parser.parse_args()

    feries = pd.read_csv(args.feries, sep=",", dtype=str, encoding="utf-8-sig")
    cal = pd.read_csv(args.calendrier, sep=";", dtype=str, encoding="utf-8-sig", keep_default_na=False)
    n_before = len(cal)
    columns = list(cal.columns)

    # Dates converties temporairement (non écrites) pour la correspondance
    f_dates = pd.to_datetime(feries["Date"].str.strip(), format="%Y-%m-%d", errors="coerce")
    c_dates = pd.to_datetime(cal["date"].str.strip(), format="%d/%m/%Y", errors="coerce")
    n_bad_f, n_bad_c = int(f_dates.isna().sum()), int(c_dates.isna().sum())
    ferie_set = set(f_dates.dropna())

    cal["ferie"] = c_dates.isin(ferie_set).map({True: "True", False: "False"})
    cal = cal[columns]

    print(f"Lignes avant traitement : {n_before:,} | après : {len(cal):,}")
    if n_bad_f or n_bad_c:
        print(f"Dates non lisibles : fichier fériés {n_bad_f} | calendrier {n_bad_c}")
    print("\nJours fériés renseignés par année :")
    per_year = cal.loc[cal["ferie"] == "True", "annee"].value_counts().sort_index()
    print(per_year.rename("fériés").to_string())
    print(f"\nTotal True : {int((cal['ferie'] == 'True').sum()):,} | "
          f"total False : {int((cal['ferie'] == 'False').sum()):,}")
    outside = sorted(set(f_dates.dropna()) - set(c_dates.dropna()))
    print(f"\nDates fériées hors du calendrier journalier : {len(outside)}")
    for d in outside:
        noms = feries.loc[f_dates == d, "Nom"].tolist()
        print(f"   {d.date()} {' / '.join(map(str, noms))}")

    cal.to_csv(args.calendrier, sep=";", index=False, encoding="utf-8-sig")
    print(f"\nCalendrier enrichi écrit : {args.calendrier.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
