# Diagnostic de la convention horaire de `t_1h`

Généré le 2026-12-06 par `diagnostic_fuseau_horaire.py` sur l'extraction 2020-2025 (2026 non lu). Heures = heures de l'horodate brute naïve, en **début** d'intervalle (t_1h − 1 h).

## 1. Preuves directes (métadonnées et format)

Documentation officielle (portail opendata.paris.fr, consultée lors du diagnostic, à revérifier) :
- jeu `comptages-routiers-permanents-historique` (source des fichiers `.txt` utilisés) : « L'horodate horaire est effectué en fin de période d'élaboration sur la base du Fuseau horaire Europe Paris - Berlin UTC +1 » ; métadonnée `timezone` : nulle ;
- jeu `comptages-routiers-permanents` (13 mois) : champ `t_1h` de type `datetime`, « Horodate horaire (fin de la période d'élaboration) au format ISO : YYYY-MM-DD HH:MM:SS » ; métadonnée `timezone` = `Europe/Paris` ; l'API sérialise en `+00:00` (conversion par la plateforme, pas une information de la source) ;
- la notice PDF n'a pas pu être lue automatiquement.

La mention « UTC +1 » est compatible avec deux lectures : heure légale de Paris (UTC+1 l'hiver, UTC+2 l'été) ou décalage fixe UTC+1 toute l'année (« heure d'hiver »). La métadonnée ne tranche donc pas.

Format des chaînes `t_1h` de l'extraction :

| pattern | n_rows | first | last | has_offset |
|---|---|---|---|---|
| 9999-99-99 99:99:99 | 8802904 | 2020-01-01 01:00:00 | 2026-01-01 00:00:00 | False |

Effectifs : {'rows_read': 8802904, 'rows_unparseable': 0, 'rows_outside_2020_2025': 0, 'rows_in_perimeter': 8802904, 'minutes_or_seconds_not_zero': 0}

## 2. Structure des jours de changement d'heure (preuve quasi directe)

Attendu si **heure légale naïve** : 23 heures distinctes au printemps (une heure absente), 24 libellés pour 25 heures à l'automne (doublon ou fusion d'une heure). Attendu si **décalage fixe** (UTC, UTC+1) : 24 heures distinctes chaque jour, aucun doublon spécifique.

Jour du changement (J) :

| kind | direction | transitions | distinct_hours_median | share_24h_min | dup_keys_total | dup_contradictory |
|---|---|---|---|---|---|---|
| autumn | PE | 6 | 24.00 | 1.00 | 0 | 0 |
| autumn | PI | 6 | 24.00 | 1.00 | 0 | 0 |
| spring | PE | 5 | 24.00 | 1.00 | 0 | 0 |
| spring | PI | 5 | 24.00 | 1.00 | 0 | 0 |

Jours de référence (J−7 et J+7, mêmes jours de semaine) :

| kind | direction | distinct_hours_median | share_24h_min | dup_keys_total |
|---|---|---|---|---|
| autumn | PE | 24.00 | 1.00 | 0 |
| autumn | PI | 24.00 | 1.00 | 0 |
| spring | PE | 24.00 | 1.00 | 0 |
| spring | PI | 24.00 | 1.00 | 0 |

Aucune heure n'est absente pour la majorité des tronçons un jour de changement d'heure.

Valeurs des heures nocturnes le jour J rapportées aux mêmes heures de J−7 / J+7 (médiane par tronçon, 2022-2025 ; heure = début d'intervalle naïf). Si deux heures réelles étaient fusionnées à l'automne, `q` doublerait sur l'heure concernée ; une heure printanière inexistante serait vide ou atypique :

| kind | hour_start | q_ratio | q_ratio_min | q_ratio_max | k_ratio | share_k_missing |
|---|---|---|---|---|---|---|
| autumn | 0 | 0.97 | 0.94 | 1.02 | 0.97 | 0.15 |
| autumn | 1 | 0.99 | 0.92 | 1.01 | 1.00 | 0.15 |
| autumn | 2 |  |  |  |  | 1.00 |
| autumn | 3 | 0.78 | 0.73 | 0.87 | 0.78 | 0.16 |
| autumn | 4 | 0.90 | 0.86 | 0.92 | 0.91 | 0.15 |
| autumn | 5 | 0.94 | 0.92 | 1.02 | 0.95 | 0.15 |
| spring | 0 | 0.93 | 0.87 | 1.03 | 0.88 | 0.16 |
| spring | 1 |  |  |  |  | 1.00 |
| spring | 2 |  |  |  |  | 1.00 |
| spring | 3 | 1.30 | 1.23 | 1.55 | 1.29 | 0.16 |
| spring | 4 | 1.19 | 1.11 | 1.43 | 1.19 | 0.16 |
| spring | 5 | 1.05 | 0.96 | 1.20 | 1.05 | 0.16 |

Impact de la règle d'exclusion selon la borne localisée (jours de changement, 2020-2025). L'ingestion actuelle localise la **fin** (t_1h) ; localiser le **début** (t_1h − 1 h) désigne l'heure réellement inexistante ou double :

| localized_bound | flag | n_rows | n_rows_k_filled | t_1h_hours |
|---|---|---|---|---|
| end_t_1h | nonexistent | 835 | 0 | 02:00 |
| end_t_1h | ambiguous | 1002 | 839 | 02:00 |
| start | nonexistent | 835 | 0 | 03:00 |
| start | ambiguous | 1002 | 0 | 03:00 |

Dates concentrant le plus de doublons (iu_ac, t_1h) dans toute l'extraction :

| date | n_duplicate_rows |
|---|---|
| 2023-12-01 | 4008 |
| 2023-12-02 | 4008 |
| 2023-12-03 | 4008 |
| 2023-12-04 | 4008 |
| 2023-12-05 | 4008 |
| 2023-12-06 | 4008 |
| 2023-12-07 | 4008 |
| 2023-12-08 | 4008 |
| 2023-12-09 | 4008 |
| 2023-12-10 | 4008 |
| 2023-12-11 | 4008 |
| 2023-12-12 | 4008 |
| 2023-12-13 | 4008 |
| 2023-12-14 | 4008 |
| 2023-12-15 | 4008 |

## 3. Décalage des profils horaires (indice statistique)

Jours comparables : mardi-jeudi, hors fériés, ponts, veilles/lendemains de férié, vacances scolaires (calendrier D8). Fenêtres : 21 jours avant / après J (J exclu). `shift_h` = décalage (pas de 0,05 h) minimisant l'écart entre profils centrés-réduits ; négatif = la courbe « après » est plus tôt. Attendu si décalage fixe : ≈ −1 h au printemps, ≈ +1 h à l'automne ; si heure légale : ≈ 0.

### Par changement d'heure

| year | kind | direction | n_days_before | n_days_after | shift_h | error_ratio_vs_no_shift | morning_rise_h_delta | evening_fall_h_delta | reading |
|---|---|---|---|---|---|---|---|---|---|
| 2020 | spring | PE | 9 | 3 | -0.20 | 0.82 | -0.03 | 0.12 | about_0h |
| 2020 | spring | PI | 9 | 3 | -0.20 | 0.83 | -0.12 | 0.19 | about_0h |
| 2020 | autumn | PE | 6 | 3 | -0.45 | 0.59 | -0.30 | -1.01 | other |
| 2020 | autumn | PI | 6 | 3 | -0.35 | 0.60 | -0.33 | -0.86 | about_0h |
| 2021 | spring | PE | 9 | 5 | -0.10 | 0.87 | -0.18 | 0.19 | about_0h |
| 2021 | spring | PI | 9 | 5 | -0.10 | 0.90 | -0.22 | 0.31 | about_0h |
| 2021 | autumn | PE | 6 | 4 | -0.10 | 0.70 | -0.04 | -0.21 | about_0h |
| 2021 | autumn | PI | 6 | 4 | -0.05 | 0.99 | -0.08 | -0.21 | about_0h |
| 2022 | spring | PE | 9 | 9 | 0.05 | 0.99 | 0.00 | -0.16 | about_0h |
| 2022 | spring | PI | 9 | 9 | 0.05 | 0.97 | -0.11 | -0.11 | about_0h |
| 2022 | autumn | PE | 6 | 5 | 0.30 | 0.75 | 0.20 | 0.42 | about_0h |
| 2022 | autumn | PI | 6 | 5 | 0.55 | 0.61 | 0.41 | -0.01 | other |
| 2023 | spring | PE | 9 | 8 | -0.10 | 0.89 | 0.02 | -0.42 | about_0h |
| 2023 | spring | PI | 9 | 8 | -0.10 | 0.87 | 0.04 | -0.56 | about_0h |
| 2023 | autumn | PE | 6 | 6 | -0.15 | 0.72 | -0.16 | -0.13 | about_0h |
| 2023 | autumn | PI | 6 | 6 | -0.15 | 0.60 | -0.12 | -0.17 | about_0h |
| 2024 | spring | PE | 9 | 2 |  |  |  |  | undetermined |
| 2024 | spring | PI | 9 | 2 |  |  |  |  | undetermined |
| 2024 | autumn | PE | 6 | 5 | -0.05 | 0.99 | -0.04 | -0.16 | about_0h |
| 2024 | autumn | PI | 6 | 5 | -0.05 | 0.98 | -0.06 | -0.23 | about_0h |
| 2025 | spring | PE | 9 | 6 | 0.30 | 0.35 | 0.08 | 0.58 | about_0h |
| 2025 | spring | PI | 9 | 6 | 0.30 | 0.49 | 0.09 | 0.72 | about_0h |
| 2025 | autumn | PE | 6 | 4 | 0.10 | 0.86 | 0.09 | -0.10 | about_0h |
| 2025 | autumn | PI | 6 | 4 | 0.05 | 0.84 | 0.08 | 0.05 | about_0h |

### Synthèse par période (2020-2021 : confinements, couvre-feux — lecture fragile)

| period | kind | direction | median | min | max | count |
|---|---|---|---|---|---|---|
| 2020-2021 | autumn | PE | -0.28 | -0.45 | -0.10 | 2 |
| 2020-2021 | autumn | PI | -0.20 | -0.35 | -0.05 | 2 |
| 2020-2021 | spring | PE | -0.15 | -0.20 | -0.10 | 2 |
| 2020-2021 | spring | PI | -0.15 | -0.20 | -0.10 | 2 |
| 2022-2025 | autumn | PE | 0.03 | -0.15 | 0.30 | 4 |
| 2022-2025 | autumn | PI | 0.00 | -0.15 | 0.55 | 4 |
| 2022-2025 | spring | PE | 0.05 | -0.10 | 0.30 | 3 |
| 2022-2025 | spring | PI | 0.05 | -0.10 | 0.30 | 3 |

### Dates placebo (J-42 et J+42 jours, sans changement d'heure)

| kind | direction | median | min | max | count |
|---|---|---|---|---|---|
| autumn | PE | -0.05 | -0.10 | 0.20 | 11 |
| autumn | PI | -0.00 | -0.15 | 0.30 | 11 |
| spring | PE | 0.10 | -0.10 | 0.15 | 11 |
| spring | PI | 0.15 | -0.15 | 0.20 | 11 |

Plus grand |décalage| placebo : +0.30 h.

### Par tronçon (2022-2025) : part des tronçons selon le décalage lu (tolérance ±0,35 h)

| kind | direction | about_+1h | about_-1h | about_0h | other | undetermined |
|---|---|---|---|---|---|---|
| autumn | PE | 0.02 | 0.01 | 0.51 | 0.32 | 0.15 |
| autumn | PI | 0.03 | 0.00 | 0.63 | 0.29 | 0.05 |
| spring | PE | 0.01 | 0.00 | 0.52 | 0.19 | 0.28 |
| spring | PI | 0.00 | 0.01 | 0.51 | 0.15 | 0.32 |

## 4. Lecture

- Structure : médiane des heures distinctes par tronçon le jour J = 24 (printemps), 24 (automne) ; doublons le jour J d'automne : 0.
- Profils 2022-2025 : 0/16 mesures compatibles avec un décalage fixe, 13/16 compatibles avec l'heure légale.

**Conclusion proposée (à valider)** : les profils ne se décalent pas aux changements d'heure (comme aux dates placebo) alors qu'une horloge à décalage fixe imposerait ±1 h : les horodates suivent l'**heure légale de Paris**. Mais chaque jour compte exactement 24 créneaux, sans heure absente au printemps ni heure répétée à l'automne : la source **étiquette 24 créneaux locaux par jour**. Le créneau printanier inexistant et le créneau automnal double sont donc des valeurs produites par la source (voir le tableau des heures nocturnes pour leur nature).

**Point à corriger (après validation)** : l'ingestion localise la fin d'intervalle (t_1h). Elle exclut ainsi 839 valeurs de k renseignées (t_1h = 02:00 à l'automne : heure réelle [01:00, 02:00) sans ambiguïté), alors que les créneaux réellement inexistants ou doubles (début 02:00) ne contiennent que 0 valeur(s) renseignée(s). Localiser le **début** d'intervalle (t_1h − 1 h) n'exclurait que des lignes vides. Le fuseau `Europe/Paris` reste correct.

## 5. Incertitudes

- Un décalage fixe (UTC ou UTC+1) se distinguerait par un décalage de ±1 h des profils : non observé. UTC et UTC+1 fixes ne seraient d'ailleurs pas distinguables entre eux par cette méthode.
- Le décalage d'un profil est un indice comportemental, pas une preuve : il est jugé ici avec des témoins (placebo) et sur des jours comparables.
- 2020-2021 sont présentés mais exclus des conclusions (confinements).
- La documentation de l'historique (« UTC +1 ») est lue ici comme le fuseau Europe/Paris ; le comportement (profils stables) et la structure (créneaux impossibles vides) écartent un décalage fixe.
- Le diagnostic ne modifie pas le pipeline : `time.source_timezone` et `time.dst_ambiguous_policy` restent inchangés jusqu'à validation.
