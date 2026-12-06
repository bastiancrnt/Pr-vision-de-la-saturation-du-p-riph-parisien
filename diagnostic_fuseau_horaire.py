"""Diagnostic de la convention horaire de `t_1h` (question ouverte de DECISIONS.md).

Lit l'extraction brute (avant tout traitement des changements d'heure), restreinte à 2020-2025 : 2026 n'est
jamais lu (filtre appliqué dès le chargement). La logique est dans `periph.analysis.timezone_diagnostic`.

Sorties (reports/diagnostic_fuseau_horaire/) :
- rapport_fuseau_horaire.md : synthèse, preuves directes / indices statistiques, conclusion et incertitudes ;
- structure_jours_changement.csv : effectifs, heures absentes ou répétées, doublons, J et J±7 ;
- decalages_profils.csv : décalage des profils horaires (changements d'heure et dates placebo) ;
- decalages_par_troncon.csv : décalage par tronçon et par changement d'heure.

Usage : python diagnostic_fuseau_horaire.py [--input data/periph_2020_2025.parquet] [--window-days 21]
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from periph.analysis import timezone_diagnostic as tzd  # noqa: E402
from periph.config import load_settings  # noqa: E402
from periph.features.calendar import build_daily_calendar, french_public_holidays, load_vacation_periods  # noqa: E402
from periph.ingestion import directions_from_labels, read_raw_table, to_numeric  # noqa: E402

YEARS = list(range(2020, 2026))          # périmètre de développement ; 2026 exclu (D7)
COVID_YEARS = (2020, 2021)               # confinements / couvre-feux : comportements atypiques
PLACEBO_OFFSETS_DAYS = (-42, 42)         # dates témoins sans changement d'heure (fenêtres disjointes de J)
OUT_DIR = Path("reports/diagnostic_fuseau_horaire")


def load(path: Path, prefixes: dict[str, str], open_code: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    raw = read_raw_table(path)
    fmt = tzd.timestamp_format_summary(raw["t_1h"])
    end_naive = tzd.parse_naive(raw["t_1h"])
    keep = (end_naive >= pd.Timestamp(YEARS[0], 1, 1)) & (end_naive <= pd.Timestamp(YEARS[-1] + 1, 1, 1))
    counts = {"rows_read": len(raw), "rows_unparseable": int(end_naive.isna().sum()),
              "rows_outside_2020_2025": int((~keep & end_naive.notna()).sum())}
    raw, end_naive = raw[keep.to_numpy()], end_naive[keep]
    k, _ = to_numeric(raw["k"])
    q, _ = to_numeric(raw["q"])
    barre, _ = to_numeric(raw["etat_barre"])
    obs = pd.DataFrame({
        "iu_ac": pd.to_numeric(raw["iu_ac"].astype("string"), errors="coerce").astype("Int64").to_numpy(),
        "direction": pd.Categorical(directions_from_labels(raw["libelle"], prefixes)),
        "start_naive": (end_naive - pd.Timedelta(hours=1)).to_numpy(),
        "k": k.astype("float32"), "q": q.astype("float32"), "etat_barre": barre.astype("float32"),
    })
    obs = obs[obs["direction"].notna()].reset_index(drop=True)
    counts["rows_in_perimeter"] = len(obs)
    counts["minutes_or_seconds_not_zero"] = int(((obs["start_naive"].dt.minute != 0)
                                                 | (obs["start_naive"].dt.second != 0)).sum())
    return obs, fmt, counts


def calendar(settings) -> pd.DataFrame:
    hol = french_public_holidays(range(YEARS[0], YEARS[-1] + 2))
    periods, asc, incomplete = load_vacation_periods(settings.paths.vacations)
    daily, _ = build_daily_calendar(dt.date(YEARS[0], 1, 1), dt.date(YEARS[-1], 12, 31), hol, periods,
                                    incomplete, asc, settings.calendar.back_to_school_days_before)
    return daily


def fmt_num(x: float, nd: int = 2) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else
                                       (f"{v:.2f}" if isinstance(v, float) else str(v)) for v in r) + " |")
    return "\n".join(lines)


def write_report(fmt: pd.DataFrame, counts: dict, structure: pd.DataFrame, ratios: pd.DataFrame,
                 impact: pd.DataFrame,
                 shifts: pd.DataFrame,
                 seg: pd.DataFrame, dups: pd.DataFrame, window: int) -> str:
    s0 = structure[structure["day_offset"] == 0]
    ref = structure[structure["day_offset"] != 0]
    struct_view = (s0.groupby(["kind", "direction"])
                   .agg(transitions=("year", "size"),
                        distinct_hours_median=("distinct_hours_per_segment_median", "median"),
                        share_24h_min=("share_segments_24_distinct_hours", "min"),
                        dup_keys_total=("duplicate_keys", "sum"),
                        dup_contradictory=("duplicate_keys_contradictory", "sum"))
                   .reset_index())
    ref_view = (ref.groupby(["kind", "direction"])
                .agg(distinct_hours_median=("distinct_hours_per_segment_median", "median"),
                     share_24h_min=("share_segments_24_distinct_hours", "min"),
                     dup_keys_total=("duplicate_keys", "sum")).reset_index())
    missing = s0[s0["hours_missing_for_most_segments"] != ""][["year", "kind", "direction",
                                                               "hours_missing_for_most_segments"]]

    rmain = ratios[~ratios["year"].isin(COVID_YEARS)]
    ratio_view = (rmain.groupby(["kind", "hour_start"])
                  .agg(q_ratio=("q_ratio_median", "median"), q_ratio_min=("q_ratio_median", "min"),
                       q_ratio_max=("q_ratio_median", "max"), k_ratio=("k_ratio_median", "median"),
                       share_k_missing=("share_k_missing", "mean")).reset_index())

    tr = shifts[shifts["is_transition"]].copy()
    pl = shifts[~shifts["is_transition"]].copy()
    tr["reading"] = tr["shift_h"].map(tzd.classify_shift)
    main = tr[~tr["year"].isin(COVID_YEARS)]
    per_tr = tr[["year", "kind", "direction", "n_days_before", "n_days_after", "shift_h", "error_ratio_vs_no_shift",
                 "morning_rise_h_delta", "evening_fall_h_delta", "reading"]]
    pooled = (tr.assign(period=np.where(tr["year"].isin(COVID_YEARS), "2020-2021", "2022-2025"))
              .groupby(["period", "kind", "direction"])["shift_h"].agg(["median", "min", "max", "count"]).reset_index())
    placebo = pl.groupby(["kind", "direction"])["shift_h"].agg(["median", "min", "max", "count"]).reset_index()
    placebo_abs = float(pl["shift_h"].abs().max()) if len(pl) else np.nan

    seg_main = seg[~seg["year"].isin(COVID_YEARS)].copy()
    seg_main["reading"] = seg_main["shift_h"].map(tzd.classify_shift)
    seg_view = (seg_main.groupby(["kind", "direction"])["reading"].value_counts(normalize=True)
                .unstack(fill_value=0.0).reset_index())

    # ---- lecture automatique (prudente)
    n_main = len(main)
    expected = main["expected_shift_if_fixed_offset"]
    match_fixed = int((np.abs(main["shift_h"] - expected) <= 0.35).sum())
    match_local = int((np.abs(main["shift_h"]) <= 0.35).sum())
    distinct_spring = s0[s0["kind"] == "spring"]["distinct_hours_per_segment_median"].median()
    distinct_autumn = s0[s0["kind"] == "autumn"]["distinct_hours_per_segment_median"].median()
    dup_autumn = int(s0[s0["kind"] == "autumn"]["duplicate_keys"].sum())
    structural_fixed = distinct_spring >= 24 and distinct_autumn <= 24 and dup_autumn == 0
    structural_local = distinct_spring <= 23

    lost = int(impact.loc[(impact["localized_bound"] == "end_t_1h"), "n_rows_k_filled"].sum())
    kept_bad = int(impact.loc[(impact["localized_bound"] == "start"), "n_rows_k_filled"].sum())
    lines = [
        "# Diagnostic de la convention horaire de `t_1h`",
        "",
        f"Généré le {dt.date.today().isoformat()} par `diagnostic_fuseau_horaire.py` sur l'extraction 2020-2025 "
        "(2026 non lu). Heures = heures de l'horodate brute naïve, en **début** d'intervalle (t_1h − 1 h).",
        "",
        "## 1. Preuves directes (métadonnées et format)",
        "",
        "Documentation officielle (portail opendata.paris.fr, consultée lors du diagnostic, à revérifier) :",
        "- jeu `comptages-routiers-permanents-historique` (source des fichiers `.txt` utilisés) : « L'horodate horaire "
        "est effectué en fin de période d'élaboration sur la base du Fuseau horaire Europe Paris - Berlin UTC +1 » ; "
        "métadonnée `timezone` : nulle ;",
        "- jeu `comptages-routiers-permanents` (13 mois) : champ `t_1h` de type `datetime`, « Horodate horaire (fin de la "
        "période d'élaboration) au format ISO : YYYY-MM-DD HH:MM:SS » ; métadonnée `timezone` = `Europe/Paris` ; l'API "
        "sérialise en `+00:00` (conversion par la plateforme, pas une information de la source) ;",
        "- la notice PDF n'a pas pu être lue automatiquement.",
        "",
        "La mention « UTC +1 » est compatible avec deux lectures : heure légale de Paris (UTC+1 l'hiver, UTC+2 l'été) "
        "ou décalage fixe UTC+1 toute l'année (« heure d'hiver »). La métadonnée ne tranche donc pas.",
        "",
        "Format des chaînes `t_1h` de l'extraction :",
        "",
        md_table(fmt[["pattern", "n_rows", "first", "last", "has_offset"]]),
        "",
        f"Effectifs : {counts}",
        "",
        "## 2. Structure des jours de changement d'heure (preuve quasi directe)",
        "",
        "Attendu si **heure légale naïve** : 23 heures distinctes au printemps (une heure absente), 24 libellés pour "
        "25 heures à l'automne (doublon ou fusion d'une heure). Attendu si **décalage fixe** (UTC, UTC+1) : 24 heures "
        "distinctes chaque jour, aucun doublon spécifique.",
        "",
        "Jour du changement (J) :",
        "",
        md_table(struct_view),
        "",
        "Jours de référence (J−7 et J+7, mêmes jours de semaine) :",
        "",
        md_table(ref_view),
        "",
        ("Heures absentes pour la majorité des tronçons le jour J :\n\n" + md_table(missing)) if len(missing)
        else "Aucune heure n'est absente pour la majorité des tronçons un jour de changement d'heure.",
        "",
        "Valeurs des heures nocturnes le jour J rapportées aux mêmes heures de J−7 / J+7 (médiane par tronçon, "
        "2022-2025 ; heure = début d'intervalle naïf). Si deux heures réelles étaient fusionnées à l'automne, "
        "`q` doublerait sur l'heure concernée ; une heure printanière inexistante serait vide ou atypique :",
        "",
        md_table(ratio_view),
        "",
        "Impact de la règle d'exclusion selon la borne localisée (jours de changement, 2020-2025). L'ingestion "
        "actuelle localise la **fin** (t_1h) ; localiser le **début** (t_1h − 1 h) désigne l'heure réellement "
        "inexistante ou double :",
        "",
        md_table(impact),
        "",
        "Dates concentrant le plus de doublons (iu_ac, t_1h) dans toute l'extraction :",
        "",
        md_table(dups) if len(dups) else "Aucun doublon.",
        "",
        "## 3. Décalage des profils horaires (indice statistique)",
        "",
        f"Jours comparables : mardi-jeudi, hors fériés, ponts, veilles/lendemains de férié, vacances scolaires "
        f"(calendrier D8). Fenêtres : {window} jours avant / après J (J exclu). `shift_h` = décalage (pas de 0,05 h) "
        "minimisant l'écart entre profils centrés-réduits ; négatif = la courbe « après » est plus tôt. "
        "Attendu si décalage fixe : ≈ −1 h au printemps, ≈ +1 h à l'automne ; si heure légale : ≈ 0.",
        "",
        "### Par changement d'heure",
        "",
        md_table(per_tr),
        "",
        "### Synthèse par période (2020-2021 : confinements, couvre-feux — lecture fragile)",
        "",
        md_table(pooled),
        "",
        f"### Dates placebo (J{PLACEBO_OFFSETS_DAYS[0]} et J+{PLACEBO_OFFSETS_DAYS[1]} jours, sans changement d'heure)",
        "",
        md_table(placebo),
        "",
        f"Plus grand |décalage| placebo : {fmt_num(placebo_abs)} h.",
        "",
        "### Par tronçon (2022-2025) : part des tronçons selon le décalage lu (tolérance ±0,35 h)",
        "",
        md_table(seg_view),
        "",
        "## 4. Lecture",
        "",
        f"- Structure : médiane des heures distinctes par tronçon le jour J = {distinct_spring:.0f} (printemps), "
        f"{distinct_autumn:.0f} (automne) ; doublons le jour J d'automne : {dup_autumn}.",
        f"- Profils 2022-2025 : {match_fixed}/{n_main} mesures compatibles avec un décalage fixe, "
        f"{match_local}/{n_main} compatibles avec l'heure légale.",
        "",
    ]
    if structural_fixed and match_fixed >= 0.75 * n_main and placebo_abs < 0.5:
        lines += ["**Conclusion proposée (à valider)** : les deux familles d'indices concordent — horloge à "
                  "**décalage fixe** (pas d'heure absente ni répétée, profils décalés de ±1 h aux changements, "
                  "pas aux dates placebo). Avec la métadonnée « UTC +1 », l'hypothèse la plus probable est "
                  "**UTC+1 fixe (heure d'hiver toute l'année)**, sans exclure UTC (voir incertitudes)."]
    elif structural_local and match_local >= 0.75 * n_main:
        lines += ["**Conclusion proposée (à valider)** : horodates en **heure légale de Paris** (heure absente au "
                  "printemps, profils stables aux changements). Le traitement actuel est cohérent."]
    elif structural_fixed and match_local >= 0.75 * n_main and placebo_abs < 0.5:
        lines += ["**Conclusion proposée (à valider)** : les profils ne se décalent pas aux changements d'heure "
                  "(comme aux dates placebo) alors qu'une horloge à décalage fixe imposerait ±1 h : les horodates "
                  "suivent l'**heure légale de Paris**. Mais chaque jour compte exactement 24 créneaux, sans heure "
                  "absente au printemps ni heure répétée à l'automne : la source **étiquette 24 créneaux locaux par "
                  "jour**. Le créneau printanier inexistant et le créneau automnal double sont donc des valeurs "
                  "produites par la source (voir le tableau des heures nocturnes pour leur nature).",
                  "",
                  f"**Point à corriger (après validation)** : l'ingestion localise la fin d'intervalle (t_1h). Elle "
                  f"exclut ainsi {lost} valeurs de k renseignées (t_1h = 02:00 à l'automne : heure réelle "
                  f"[01:00, 02:00) sans ambiguïté), alors que les créneaux réellement inexistants ou doubles "
                  f"(début 02:00) ne contiennent que {kept_bad} valeur(s) renseignée(s). Localiser le **début** "
                  f"d'intervalle (t_1h − 1 h) n'exclurait que des lignes vides. Le fuseau `Europe/Paris` reste correct."]
    else:
        lines += ["**Conclusion** : indices discordants ou insuffisants ; aucune conclusion automatique."]
    lines += [
        "",
        "## 5. Incertitudes",
        "",
        "- Un décalage fixe (UTC ou UTC+1) se distinguerait par un décalage de ±1 h des profils : non observé. UTC "
        "et UTC+1 fixes ne seraient d'ailleurs pas distinguables entre eux par cette méthode.",
        "- Le décalage d'un profil est un indice comportemental, pas une preuve : il est jugé ici avec des "
        "témoins (placebo) et sur des jours comparables.",
        "- 2020-2021 sont présentés mais exclus des conclusions (confinements).",
        "- La documentation de l'historique (« UTC +1 ») est lue ici comme le fuseau Europe/Paris ; le comportement "
        "(profils stables) et la structure (créneaux impossibles vides) écartent un décalage fixe.",
        "- Le diagnostic ne modifie pas le pipeline : `time.source_timezone` et `time.dst_ambiguous_policy` restent "
        "inchangés jusqu'à validation.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    ap.add_argument("--input", default=None, help="Parquet d'extraction (défaut : paths.raw_observations)")
    ap.add_argument("--window-days", type=int, default=21)
    args = ap.parse_args()
    s = load_settings(args.config)
    path = Path(args.input) if args.input else s.paths.raw_observations
    obs, fmt, counts = load(path, s.perimeter.direction_prefixes, s.quality.etat_barre_open)
    transitions = tzd.dst_transitions(YEARS, s.time.source_timezone)

    structure = tzd.transition_day_structure(obs, transitions)
    ratios = tzd.transition_hour_ratios(obs, transitions)
    impact = tzd.dst_rule_impact(obs, transitions, s.time.source_timezone)
    dups = tzd.duplicates_by_date(obs)
    valid = obs[(obs["etat_barre"] == s.quality.etat_barre_open) & np.isfinite(obs["k"])
                & (obs["k"] >= s.quality.k_min) & (obs["k"] <= s.quality.k_max)]
    valid = valid.drop_duplicates(["iu_ac", "start_naive"], keep=False)  # doublons exclus des profils
    del obs
    days_ok = tzd.comparable_days(calendar(s))
    daily = tzd.daily_hourly_means(valid)
    shifts = tzd.shift_table(daily, transitions, days_ok, args.window_days, PLACEBO_OFFSETS_DAYS)
    near = np.zeros(len(valid), bool)
    d = valid["start_naive"].dt.normalize()
    for t in transitions["date"]:
        near |= ((d >= t - pd.Timedelta(days=args.window_days)) & (d <= t + pd.Timedelta(days=args.window_days))).to_numpy()
    seg = tzd.segment_shifts(tzd.daily_hourly_means(valid[near], by_segment=True), transitions, days_ok,
                             args.window_days)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    structure.to_csv(OUT_DIR / "structure_jours_changement.csv", index=False)
    ratios.to_csv(OUT_DIR / "heures_nocturnes_jours_changement.csv", index=False)
    shifts.to_csv(OUT_DIR / "decalages_profils.csv", index=False)
    seg.to_csv(OUT_DIR / "decalages_par_troncon.csv", index=False)
    report = write_report(fmt, counts, structure, ratios, impact, shifts, seg, dups, args.window_days)
    (OUT_DIR / "rapport_fuseau_horaire.md").write_text(report, encoding="utf-8")
    print(f"Rapport : {OUT_DIR / 'rapport_fuseau_horaire.md'}")


if __name__ == "__main__":
    main()
