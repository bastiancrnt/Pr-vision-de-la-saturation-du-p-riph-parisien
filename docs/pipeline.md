# Pipeline de prévision — documentation technique

Ce document décrit l'architecture du package `periph`, le flux des données, les règles de validation temporelle
et la manière de faire évoluer le projet. Les décisions de projet sont dans [`DECISIONS.md`](../DECISIONS.md).
Toutes les valeurs modifiables sont dans [`configs/default.yaml`](../configs/default.yaml).

## 1. Objectif scientifique

**Objectif principal (D18)** : une prévision annuelle du taux d'occupation `k` (D4), à maille
**hebdomadaire**, actualisée chaque semaine, puis désagrégée en jours, en heures et en tronçons (anneaux `PI_`
et `PE_`, D3). Trois stratégies sont comparées sur les mêmes observations :

- **A** — prévision annuelle initiale, émise avant l'année cible, figée toute l'année (référence) ;
- **B** — A corrigée chaque semaine par les écarts récents entre A et le réel (additif, multiplicatif,
  pondération de récence, atténuation avec l'horizon) ;
- **C** — nouvelle prévision indépendante chaque semaine (modèle réajusté selon sa propre fréquence,
  anomalie récente actualisée à chaque émission).

Deux approches spatiales sont comparées (D20) : `ring` (prévision par cercle PI/PE puis répartition entre
tronçons) et `segment` (prévision directe par tronçon).

Les scénarios horaires H+1, H+3, H+24 et `day_ahead` (D15) restent implémentés et testés mais sont en pause :
groupe d'étapes `hourly`, hors du groupe `all`.

## 2. Arborescence

```
configs/
  default.yaml              configuration complète (seule source des paramètres métier)
  sample_2024.yaml          échantillon 2024 pour vérification rapide (hérite de default.yaml)
  experiments/              variantes d'expérience (ex. train_from_2022.yaml : entraînement sans 2020-2021)
src/periph/
  config.py                 chargement / validation de la config ; constantes des scripts d'analyse (D7, D9, D10)
  grid.py                   grille horaire UTC, attributs locaux, matrices temps x tronçon (PanelMatrices)
  ingestion.py              lecture du Parquet source, horodatage et heure d'été, périodes, exclusion de 2026
  validation.py             contrôles de schéma et d'intégrité (clés, types, infinis, bornes)
  topology.py               chaînage des anneaux, voisins amont/aval, distances, opérateurs de voisinage
  profiles.py               profils historiques tronçon x (jour, heure) ajustés sur un masque explicite
  quality/
    states.py               états d'une cellule (valide, k manquant, barré, invalide, absent…) et motifs d'exclusion
    cleaning.py             déduplication (identiques / contradictoires), qualification des observations
    panel.py                panel complet, interruptions et leur catégorie, couverture
    selection.py            sélection des tronçons cibles (table, rien n'est supprimé)
  reconstruction/
    methods.py              méthodes de reconstruction, séries hors ligne et causale, origine de chaque valeur
    evaluation.py           évaluation par masquage d'observations réelles
  analysis/
    spatial_correlation.py  corrélations brutes / résiduelles / décalées par distance (un anneau à la fois)
    timezone_diagnostic.py  diagnostic de la convention horaire de t_1h (structure des jours de changement,
                            décalage des profils, dates placebo) ; utilisé par diagnostic_fuseau_horaire.py
  features/
    catalog.py              description et disponibilité temporelle de chaque variable
    calendar.py             fériés calculés, ponts, vacances (D8), rentrée, variables horaires
    temporal.py             retards, fenêtres glissantes, variations, retards saisonniers
    spatial.py              voisins amont/aval, agrégats locaux, indicateurs d'anneau
  modeling/
    targets.py              instant d'ancrage et horizon selon le scénario
    dataset.py              assemblage du dataset d'un scénario et contrôles
    splits.py               plis chronologiques, période de préparation, garde-fous backtest
  models/
    base.py                 interface ForecastModel, registre, modèles par groupe
    baselines.py            persistance, naïf saisonnier, profil historique
    linear.py               ridge (numpy)
  weekly/                   prévision annuelle à maille hebdomadaire (D18-D22)
    calendar_weeks.py       semaines ISO (52/53), heures attendues, types de jour, variables calendaires hebdomadaires
    aggregation.py          cellules -> moyennes journalières / hebdomadaires par cercle ou tronçon, couvertures
    issuance.py             calendrier d'émission, date limite des données (latence), cibles, horizons
    models.py               modèles de niveau hebdomadaire : moyenne historique, même semaine, régression calendaire
    revision.py             stratégie B : corrections de A (additive, multiplicative, récence, atténuation)
    rolling.py              stratégie C : réentraînement périodique + actualisation hebdomadaire de l'anomalie
    versioning.py           stockage Parquet en ajout seul des versions de prévision, requêtes
    simulation.py           simulation chronologique d'une année cible (A, B, C) sans lecture de fichier
  disaggregation/
    hierarchy.py            coefficients conditionnels avec repli hiérarchique (effectifs, dispersion, stabilité)
    daily.py                coefficients journaliers (semaine -> jour), normalisés par les heures du jour
    hourly.py               profils horaires (jour -> heure, par tronçon), changements d'heure
    spatial.py              parts des tronçons dans leur cercle (approche ring)
    chain.py                facteurs de forme d'une année : niveau hebdomadaire -> cellules (heure, tronçon)
    reconciliation.py       bornage conservant la moyenne journalière, contrôles de cohérence entre niveaux
  evaluation/
    metrics.py              MAE, RMSE, biais, R², classes de congestion, gain vs référence
    backtesting.py          validation chronologique, prévisions individuelles, tables de métriques
    weekly.py               évaluation A/B/C : semaine appariée, jour, heure, oracles, révisions successives
  pipeline/
    steps.py                étapes (coordination uniquement) et groupes
    runner.py               exécution ordonnée, cache par empreinte, journal
  artifacts.py              écriture atomique des artefacts, empreintes
  run_context.py            dossier d'exécution, config figée, commit git, journalisation
  reporting.py              rapport Markdown de synthèse d'une exécution, puis rapport PDF principal (D28, D29)
  report/                   document de rapport (sections, figures, tableaux numérotés), rendu PDF (reportlab),
                            style des graphiques, manifeste d'exhaustivité, rapport générique d'un dossier
  run_analysis/             analyse complète d'un dossier d'exécution hebdomadaire (D29) : contexte et
                            provenance, évaluation hebdomadaire, facteurs de forme, mailles fines, statistiques,
                            sections/s00..s17 (une famille d'analyse par module), runner, CLI
  pdf_report.py             rapport PDF générique d'un dossier de résultats (figures, CSV, Markdown, JSON)
  cli.py, __main__.py       point d'entrée `python -m periph`
tests/                      tests unitaires et de bout en bout sur données synthétiques
docs/pipeline.md            ce document
data/                       données brutes (lecture seule) et artefacts (ignorés par git)
  processed/                artefacts intermédiaires partagés entre exécutions
artifacts/runs/<id>/        sorties d'une exécution (config, journal, prévisions, métriques, rapport)
```

Les scripts à la racine (`extract_periph.py`, `analyse_*.py`, `diagnostic_fuseau_horaire.py`, `eda_dashboard.py`, `create_calendrier.py`…)
restent des outils d'exploration. `create_calendrier.py` et `analyse_correlations_spatiales.py` réutilisent
désormais la logique du package (calendrier D8, chaînage topologique, corrélation colonne à colonne).

## 3. Dépendances entre modules

Sens unique, sans cycle :

```
config ─┬─> grid ─> profiles
        ├─> ingestion ─> quality.states
        ├─> quality.cleaning / panel / selection
        ├─> topology ─> (features.spatial, reconstruction, analysis)
        ├─> reconstruction.methods ─> reconstruction.evaluation
        ├─> features.catalog <─ features.temporal, features.spatial ; features.calendar
        ├─> modeling.targets, modeling.splits ─> modeling.dataset (assemble features)
        ├─> models.base ─> models.baselines, models.linear
        ├─> evaluation.metrics ─> evaluation.backtesting (utilise models, splits)
        ├─> weekly.calendar_weeks (features.calendar), weekly.aggregation (grid), weekly.issuance
        ├─> disaggregation.hierarchy ─> daily, hourly, spatial ─> chain (+ reconciliation)
        ├─> weekly.models ─> weekly.revision, weekly.rolling ─> weekly.simulation (disaggregation, splits)
        └─> weekly.versioning ; evaluation.weekly (weekly.simulation, evaluation.metrics)
pipeline.steps (appelle tout ce qui précède) ─> pipeline.runner ─> cli
```

Indépendance des méthodes : la prévision hebdomadaire ne produit qu'un niveau par (unité, semaine) ; les
désagrégations ne produisent que des facteurs de forme. Modifier l'une ne demande aucune modification de
l'autre (`ShapeModel.cells(levels)` est linéaire en niveau, avant bornage).

Les modules métier n'importent jamais `pipeline`. Les étapes ne contiennent que de la coordination
(lire un artefact, appeler une fonction métier, écrire le résultat).

## 4. Flux des données et étapes

| étape | entrée | sortie (`data/processed/`) |
|---|---|---|
| `ingest` | Parquet source | `observations.parquet`, `quality/exclusions.parquet`, effectifs par motif et par état |
| `topology` | `arcs.csv`, observations | `topology/segments.parquet`, `neighbours.parquet`, anomalies, contrôle vs observations |
| `panel` | observations, topologie | `panel.npz` (k, état, q), `quality/gaps.parquet`, couverture par tronçon et année |
| `selection` | panel | `segments_selection.parquet/.csv` (heures attendues, présentes, valides, fermées ; couverture sur la période de préparation, décision, motif) |
| `spatial_analysis` | panel, voisins | corrélations par paire, par distance et décalage, profondeur de voisinage suggérée |
| `reconstruction` | panel, interruptions | modèle ajusté, séries `k_offline` et `k_causal` avec l'origine de chaque valeur, heures reconstruites par tronçon (`by_segment_preparation.csv`) |
| `reconstruction_evaluation` | panel | erreurs par méthode et durée masquée |
| `calendar` | vacances, fériés calculés | calendrier journalier, conflits d'attribution D8, écarts au fichier de fériés |
| `weekly_aggregation` | panel, sélection, reconstruction, calendrier | `weekly/calendar_weeks.parquet`, `weekly/units_weekly.parquet`, `weekly/units_daily.parquet` (moyennes observées et avec reconstructions, heures attendues / observées / reconstruites, couvertures temporelle, spatiale, par cellule), part de semaines utilisables par année |
| `weekly_reconstruction` | panel, sélection, topologie, calendrier | `weekly_reconstruction/` : `segment_weeks`, `ring_weeks`, `segment_days`, `ring_days` (admissibilité 19 h / 4 jours, heures observées / reconstruites, journées directes, couvertures, méthodes, provenance, date limite d'information = fin de semaine, fin d'ajustement des paramètres), `cells` (valeurs horaires reconstruites, méthode, durée du trou, voisins observés), `method_usage.csv`, `summary.json` (D23-D24) |
| `weekly_simulation` | agrégations, reconstruction adaptative, panel | `artifacts/runs/<id>/forecasts/` (versions, ajout seul), `weekly/<année>/<approche>/` (coefficients, effectifs, dispersion, stabilité, niveaux de repli, cohérence), `weekly/metrics/`, `weekly/coverage/` (paramètres, statut des semaines par année avec comparaison D19, motifs, poids, méthodes, ensembles d'apprentissage), `experiment.json` + ligne de `runs/experiments.csv` (D27) |
| `datasets` (groupe `hourly`) | tout ce qui précède | `datasets/<scénario>.parquet` + catalogue des variables |
| `train_evaluate` (groupe `hourly`) | datasets | `artifacts/runs/<id>/cv/` : prévisions individuelles, métriques |
| `report` | artefacts | `artifacts/runs/<id>/report.md`, `rapport.pdf`, `analysis/` (D29) |
| `final_backtest` | données 2026 (sur autorisation) | `artifacts/runs/<id>/final_backtest/` |

**Cache** : chaque étape a une empreinte (sections de configuration utilisées, fichiers d'entrée, code des
modules concernés, empreintes des étapes amont). Si elle n'a pas changé, l'étape est sautée. Modifier
`selection.min_valid_coverage` rejoue la sélection et l'aval, pas l'ingestion. Le contenu du fichier
`selection.segments_file` entre dans l'empreinte (modifier la liste rejoue la sélection). Modifier
`training.start_date` ne rejoue aucune étape de préparation ni les datasets (testé).

**Traçabilité** : chaque exécution fige dans son dossier `config.yaml` (résolue), `run_metadata.json`
(commit git, modifications non commitées, versions), `steps.json` (empreinte de chaque étape utilisée) et
`pipeline.log`.

## 5. Commandes

Depuis la racine du dépôt, venv activé. Soit installer le package une fois (`python -m pip install -e .`),
soit préfixer par `$env:PYTHONPATH = "src"` dans PowerShell.

```powershell
python -m periph steps                                   # étapes et groupes
python -m periph check-config                            # valider la configuration
python -m periph run                                     # préparation + prévision hebdomadaire + rapport
python -m periph run --steps prepare                     # préparation des données
python -m periph run --steps weekly_aggregation --with-deps   # agrégations hebdomadaires seules
python -m periph run --steps weekly                      # reconstruction adaptative + simulation A/B/C 2024-2025 + rapport
python -m periph run --steps weekly --config configs/experiments/coverage_legacy.yaml          # référence D19
python -m periph run --steps weekly --config configs/experiments/adaptive_no_error_filter.yaml # sans filtre
python -m periph run --steps weekly --config configs/experiments/adaptive_weighted.yaml        # pondération
python -m periph analyse artifacts/runs/<id>             # analyse complète d'une exécution + rapport.pdf (D29)
python -m periph rapport artifacts/runs/<id>             # régénérer seulement le PDF (aucun calcul)
python -m periph.pdf_report <dossier>                    # PDF générique d'un autre dossier de résultats
python -m periph run --steps weekly --set weekly_forecast.spatial_approaches=[ring]   # une approche
python -m periph run --steps hourly                      # scénarios horaires (en pause, D18)
python -m periph run --set selection.min_valid_coverage=0.7   # surcharge ponctuelle
python -m periph run --force                             # tout rejouer
python -m periph run --config configs/sample_2024.yaml   # échantillon 2024 (~1 min)
python -m periph run --config configs/experiments/train_from_2022.yaml --steps train_evaluate report  # D17
python diagnostic_fuseau_horaire.py                       # diagnostic du fuseau horaire (~1 min)
python -m pytest                                         # tests (données synthétiques)
```

Backtest final (2026), uniquement sur décision explicite : renseigner `paths.backtest_observations`
(Parquet au même schéma que l'extraction), passer `periods.backtest_enabled: true`, puis
`python -m periph run --steps final_backtest --with-deps --confirm-final-backtest`.

## 6. Paramètres

Tous dans `configs/default.yaml`, commentés. Principaux groupes : chemins ; fuseau et convention
d'horodatage ; périodes (développement, backtest réservé) ; règles de qualité ; seuil de sélection ; durées
des interruptions (courte / moyenne / longue) ; méthodes et ordre de priorité de reconstruction ; voisinage
spatial ; retards et fenêtres temporelles ; calendrier ; scénarios de prévision ; plis ; modèles ;
métriques. Les valeurs marquées `[PROVISOIRE]` sont des hypothèses de travail.

Une configuration d'expérience peut hériter d'une autre (`extends: default.yaml`) et n'écrire que ses
différences (exemple : `configs/sample_2024.yaml`).

## 7. Validation temporelle et prévention des fuites

1. **2026 n'entre jamais dans le développement.** L'ingestion retire les lignes de la période de
   backtest dès la lecture (seul leur nombre est conservé). Les plis sont refusés à la validation de la
   configuration s'ils débordent sur cette période. `assert_development_only` est vérifié sur les
   observations et sur chaque dataset. Le backtest exige deux autorisations (configuration + option CLI).
2. **Découpage chronologique uniquement** : plis à fenêtre croissante, déterminés par l'horodate de la cible.
   `training.start_date` peut relever le début d'entraînement (comparaison 2020-2021, D17) sans toucher la
   période de préparation ni les validations.
3. **Période de préparation** = du début du premier entraînement au début de la première validation.
   Sélection des tronçons, coefficients de reconstruction, profils et corrélations y sont ajustés : aucun
   pli de validation ne les influence. Les transformations des modèles (imputation, normalisation,
   encodage) sont ajustées dans `fit`, sur l'entraînement du pli.
4. **Disponibilité de chaque variable** (catalogue exporté avec chaque dataset) :
   - `observed_at_anchor` : calculée à l'ancre a = t − h (dernière heure disponible à l'émission) ;
     les fenêtres glissantes se terminent à l'ancre ; les retards saisonniers utilisent
     t − P·⌈h/P⌉ ≤ a ;
   - `known_in_advance` : calendrier de l'heure cible ;
   - `fitted_on_preparation` : profil historique ;
   - `static` : position sur l'anneau.
   La même construction sert à l'entraînement, à la validation, au backtest et servira en production.
5. **Contrôles automatisés** : vérification du catalogue (aucun décalage positif), vérification ligne
   par ligne des retards saisonniers, cohérence ancre / cible / horizon, test de perturbation (modifier
   toutes les mesures après une date ne change aucune variable des lignes ancrées avant cette date),
   contrôle d'absence de cible d'entraînement postérieure au début de validation.
6. **Reconstruction et disponibilité** (D12) : seules les méthodes causales alimentent les variables
   (`dataset.input_series: causal`). Leur éligibilité dépend de l'ancienneté de la dernière observation
   (≤ `reconstruction.max_gap_hours`), seule information connue en temps réel. La reconstruction historique
   `k_offline` exige une durée totale d'interruption ≤ seuil (connue a posteriori) et peut interpoler avec
   l'après-interruption ; elle ne sert jamais aux variables.
7. **Cibles reconstruites** : exclues de toute évaluation ; exclues de l'entraînement par défaut
   (`dataset.train_on_reconstructed_targets: false`).
8. **Comparaison des modèles** : métriques sur l'ensemble commun de lignes (prévu par tous les modèles),
   taux de couverture de chaque modèle publié à part.
9. **Prévision hebdomadaire (D19, D22)** :
   - date limite des données d'une émission = minuit local `issue_date − data_latency_days + 1` (un jour de
     moins si l'émission précède `publication_hour_local`) ; seules les semaines entièrement antérieures
     servent à l'ajustement et aux corrections (`completed_weeks_mask`, garde-fou `assert_before`) ;
   - prévision initiale émise avant le lundi de la semaine ISO 1 (refus si une semaine cible est déjà
     observée) ; coefficients journaliers, parts spatiales et profils horaires ajustés sur les seules données
     antérieures, figés pour l'année et partagés par A, B et C ;
   - B et C ne lisent le réel que des semaines complètes avant l'émission (tranche `[:n_completed]`) ; les
     prévisions à plusieurs semaines n'utilisent aucune valeur réelle intermédiaire ;
   - test de perturbation : multiplier les observations postérieures à une date ne change ni A, ni les
     profils, ni aucune version B/C émise avant cette date ;
   - vérité terrain : `k_mean_observed` (observations réelles), comparée à la prévision restreinte aux mêmes
     cellules valides ; 2026 refusé dans `validation_years` à la validation de la configuration.

10. **Reconstruction adaptative (D24)** :
   - chaque semaine est reconstruite avec les seules observations disponibles à sa fin (`information_limit_local`) :
     interpolation, voisins spatiaux et journées directes (KNN, coefficient calendaire) ne lisent jamais au-delà ;
   - paramètres (profils calendaires, coefficients spatiaux, KNN) ajustés sur `[history_start, fin d'ajustement)`,
     fin d'ajustement = date limite de la première prévision initiale simulée (refus de configuration au-delà) :
     une prévision émise plus tard ne voit donc aucune reconstruction utilisant des données postérieures à sa date
     limite (les semaines qu'elle utilise sont complètes avant celle-ci) ;
   - `k_offline` (D12) n'est pas lu par la reconstruction adaptative (`with_offline=False`) ;
   - tests : perturbation des observations postérieures à une date (aucune semaine antérieure modifiée),
     perturbation des tables de reconstruction dans la simulation (aucune version antérieure modifiée) ;
   - les valeurs reconstruites ne sont jamais une vérité terrain : l'évaluation reste sur `k_mean_observed`
     et les cellules réellement observées.

## 8. Hypothèses méthodologiques (provisoires, configurables)

- `t_1h` est en heure légale Europe/Paris, fin d'intervalle (D16, validé). L'ingestion localise le DÉBUT
  d'intervalle (t_1h − 1 h) : l'heure répétée d'automne n'exclut plus que le créneau t_1h 03:00 (vide) et
  conserve les 839 valeurs de t_1h 02:00 ; au printemps, les deux créneaux impossibles (t_1h 02:00 et 03:00,
  vides) restent exclus.
- Prévision hebdomadaire : voir D18-D22 (`weekly_forecast` dans la configuration). Seuils de couverture,
  calendrier d'émission, niveaux de repli, fenêtres et méthodes de correction sont provisoires.
- Politique de couverture (D23, D25) : `weekly_forecast.coverage_policy` (`adaptive` par défaut, `legacy` =
  règle D19 de référence). Journée suffisante ≥ 19 h réellement observées (proportionnel les jours de
  changement d'heure), semaine admissible ≥ 4 journées suffisantes, sans seuil global ; cercle : heures
  équivalentes = somme des parts de tronçons observés [PROVISOIRE] ; filtre spatial horaire désactivé
  (`adaptive_coverage.spatial_filter_min_share: null`, réactivable). Filtre d'erreur 0,5 point de k
  [PROVISOIRE], pondération désactivée, garde-fous (`reliability.guards`). Paramètres de méthode choisis
  d'après l'étude `analyse_reconstruction_hebdomadaire.py` (voir D24).
- Doublon identique : mêmes `k`, `q`, `etat_barre` ; sinon contradictoire et retiré entièrement (D10).
- Sélection : couverture valide ≥ 80 % sur la période de préparation, sauf liste explicite (D9).
- Reconstruction (D12) : interruptions ≤ 24 h (`reconstruction.max_gap_hours`) ; les classes courte /
  moyenne / longue de `gaps` ne servent plus qu'aux rapports ; une interruption contenant une fermeture ou
  tronquée par le bord de la grille n'est jamais reconstruite hors ligne.
- Voisinage spatial des variables (D14) : 4 tronçons de part et d'autre ; l'étape `spatial_analysis`
  suggère 4 pour PI et PE. À comparer en performance prédictive.
- Les années 2020-2021 sont incluses dans l'entraînement par défaut (aucune exclusion silencieuse) :
  `configs/experiments/train_from_2022.yaml` permet la comparaison sur les mêmes observations (D17).
- Rentrée : semaine ISO `rentree` (D8) + indicateur journalier couvrant le jour de reprise et le jour
  ouvré précédent de la même semaine.

D9 (« aucune imputation ») reste valable pour `analyse_statistique.py` ; pour le pipeline de prévision il
est révisé par D12. `reconstruction.enabled: false` rétablit un pipeline sans reconstruction.

## 9. Ajouter un modèle

1. Créer une classe dans `src/periph/models/` héritant de `ForecastModel`, décorée par
   `@register("ma_famille")`, avec `fit(train, features, target)` et `predict(frame)`.
2. L'importer dans `src/periph/models/__init__.py`.
3. La déclarer dans `models:` de la configuration (`kind: ma_famille`, `params`, `grouping` :
   `global`, `direction` ou `segment`).
4. `python -m periph run --steps train_evaluate report` : elle est évaluée sur les mêmes plis et les
   mêmes lignes que les baselines.

Aucun module de préparation n'est à modifier. Un modèle GPU lit ses options dans `params` ; le pipeline
lui-même n'en dépend pas.

**Méthode hebdomadaire (A ou base de C)** : classe héritant de `WeeklyModel` (`src/periph/weekly/models.py`)
avec `fit(history)` (une ligne par unité et semaine utilisable, colonne `y`, variables calendaires) et
`predict(targets)` ; l'ajouter à `MODEL_KINDS` et à `WEEKLY_METHOD_KINDS` (`config.py`), puis la déclarer
dans `weekly_forecast.annual.methods`. Les désagrégations, versions et évaluations s'appliquent sans
modification. Une correction B se déclare dans `weekly_forecast.correction.variants`.

## 10. Limites actuelles

- Mémoire : un dataset complet (6 ans, ~6,5 M lignes, ~90 colonnes avec 4 voisins) occupe environ 2,5 Go
  en mémoire à l'entraînement ; la construction se fait année par année, et chaque lot ne calcule les
  variables ancrées que sur sa fenêtre utile (profondeur `lookback_h` du catalogue).
- Les quatre datasets stockent chacun les colonnes calendaires et le profil de la cible (identiques entre
  scénarios) : mutualisation possible mais non réalisée (voir compte rendu du 2026-12-06).
- La règle D5 « `t_1h` entre `date_debut` et `date_fin` » n'est pas appliquée : ces colonnes ne figurent
  pas dans l'extraction 2020-2025.
- Le backtest suppose un Parquet 2026 au même schéma que l'extraction (script d'extraction à adapter).
- Les variables météo, travaux, événements ne sont pas intégrées.
- Seuls des modèles de référence et une ridge sont implémentés ; pas encore de recherche d'hyperparamètres.
- Prévision hebdomadaire : seules les versions hebdomadaires sont stockées ; les mailles journalière et
  horaire sont recalculées exactement à partir des facteurs de forme (non persistés) lors de l'évaluation.
  Politique `legacy` : modèles entraînés sur les moyennes observées des semaines couvertes à 90 %, sans
  correction de la composition des cellules manquantes. Politique adaptative (défaut) : niveaux reconstruits ;
  l'erreur hebdomadaire estimée est un proxy non calibré (erreurs de cellules supposées indépendantes), les
  trous à cheval sur deux semaines ne sont pas interpolés à travers la frontière, la fenêtre KNN de 12
  semaines n'a pas été évaluée pour les moyennes journalières directes. La correction B et l'anomalie C ne s'appuient
  que sur les semaines de l'année cible (aucune correction possible à la première émission).
  Simulation non encore exécutée sur les données réelles.


## Rapport PDF principal et couche d'analyse (D29)

Le PDF `rapport.pdf` à la racine d'un dossier d'exécution est le document principal : il doit se suffire à
lui-même. Pour une simulation hebdomadaire, l'étape `report` lance `periph.run_analysis.analyse_run` :

1. lecture des artefacts de l'exécution (`forecasts/`, `weekly/`, `config.yaml` figé, `steps.json`,
   `experiment.json`, `report.md`, `figures/`) et des artefacts partagés de `processed_dir`, dont la provenance
   est contrôlée (empreintes des manifestes : identique / compatible / différente) ;
2. tables d'évaluation hebdomadaire (réel observé, facteur d'appariement, prévisions A/B/C appariées,
   périmètre commun B/C) et métriques des mailles fines (horaire, journalière, hebdomadaire par tronçon), mises
   en cache dans `analysis/cache/` ; les facteurs de forme sont reconstruits à l'identique si
   `weekly/<année>/<approche>/actuals.csv` est absent (exécutions antérieures), avec contrôle de fidélité ;
3. une section par famille : 00 synthèse, 01 qualité, 02 topologie et sélection, 03 reconstruction adaptative,
   04 ensembles d'apprentissage, 05 A, 06 B, 07 C, 08 comparaison A/B/C, 09 horizons, 10 journalier, 11 horaire,
   12 spatial, 13 erreurs, 14 oracles, 15 cohérence et anomalies, 16 paramètres et reproductibilité,
   17 conclusions ; sorties CSV et PNG dans `analysis/NN_famille/` ;
4. annexes : artefacts CSV complémentaires, reconstruction horaire D12 (héritée, à part), figures de la
   simulation, `report.md` intégral, contrôle d'exhaustivité ;
5. `analysis/document.json` (document sérialisé), `rapport.pdf`, `analysis/manifest.json` / `.csv`.

`python -m periph rapport <dossier>` régénère le PDF depuis `analysis/document.json` sans aucun calcul ;
`python -m periph analyse <dossier> [--force] [--no-shapes]` refait l'analyse (le cache est réutilisé si
l'exécution n'a pas changé). Une section en erreur n'empêche pas le rapport : elle est marquée, signalée dans
le manifeste et dans les anomalies.
