# DECISIONS.md — Journal des décisions

Format : contexte, options envisagées, décision, pourquoi.

---

## D1 — Sujet du projet (2026-12-04)
- **Contexte** : projet portfolio de bout en bout à construire en ~1 semaine avant des entretiens de stage data.
- **Options** : consommation électrique (RTE), carburants, offres d'emploi, rugby, trafic routier…
- **Décision** : prévision du trafic sur le boulevard périphérique parisien.
- **Pourquoi** : données françaises ouvertes, historique long (2010 →), granularité horaire, sujet concret,
  dans la continuité d'une expérience en prévision. Ruptures récentes (JO 2024, changements de vitesse et de voies)
  utiles pour travailler le drift.

## D2 — Source de données (2026-12-04)
- **Décision** : capteurs permanents de la Ville de Paris (Paris Data, API Opendatasoft).
- **Écarté** : données DIR / Bison Futé (temps réel sans historique, autoroutes concédées absentes).

## D3 — Périmètre spatial (2026-12-04)
- **Décision** : tronçons `PI_` (intérieur) et `PE_` (extérieur) du périphérique.
- **Pourquoi** : hypothèse « PI/PE = chaussée principale » vérifiée sur la donnée : chaque préfixe forme
  un anneau fermé (82 et 85 tronçons), sens de parcours cohérents avec la circulation.
  Les bretelles `AI_/SI_/AE_/SE_` sont exclues pour l'instant.

## D4 — Cible du modèle (2026-12-04)
- **Décision** : prédire `k` (taux d'occupation horaire). Affichage en classes selon la notice :
  fluide < 15 %, pré-saturé 15–30 %, saturé 30–50 %, bloqué ≥ 50 %.
- **Pourquoi** : `k` est mesuré par toutes les stations, alors que `q` (débit) ne l'est que par une partie d'entre elles.
  Un même débit peut correspondre à un trafic fluide ou saturé (diagramme fondamental) : l'occupation décrit mieux la congestion.

## D5 — Règles de nettoyage (2026-12-04)
- Garder uniquement `etat_barre` = ouvert pour l'entraînement (un axe barré n'est pas un axe fluide).
- Garder uniquement les lignes où `t_1h` est entre `date_debut` et `date_fin` du tronçon.
- Ne jamais remplacer un manquant par 0. Distinguer « jamais mesuré » de « panne ».
- Exclure `etat_trafic` des variables (dérivé de `k`).
- Jointures uniquement par `iu_ac`.

## D6 — Organisation du travail (2026-12-05)
- **Décision** : décisions et gestion de projet dans ChatGPT ; code et audits par Claude Code dans VS Code.
- **Règle** : la source de vérité est le dépôt. Toute décision est écrite ici avant d'être codée.

## D7 — Périmètre temporel (2026-12-06) — définitif
- **Décision** : conserver l'historique 2020-2025 ; analyses statistiques sur 2022-2025 par défaut (`--years`).
- **Décision** : 2026 est intégralement réservée au backtest final et n'est pas intégrée à ce stade.

## D8 — Calendrier des vacances par semaine ISO (2026-12-06) — définitif
- **Décision** : une catégorie unique par semaine ISO (lundi → dimanche), identifiée par (année ISO, n° de semaine ISO),
  jamais par l'année civile. Catégories autorisées : `normale`, `pre_vacances`, `vacances_debut`, `vacances`,
  `vacances_fin`, `rentree`.
- **Règles** : convention conservée du premier lundi ≥ date de début ; semaine précédente = `pre_vacances` ;
  première semaine de vacances = `vacances_debut` ; intermédiaires = `vacances` ; dernière semaine avant la
  semaine de rentrée = `vacances_fin` (prioritaire si elle est aussi la première) ; toute la semaine ISO contenant
  la date de reprise = `rentree`, quel que soit le jour de reprise.
- **Ajout** : indicateur journalier `est_vacances_effectives` (début inclus, reprise exclue), indépendant de la
  catégorie hebdomadaire.
- **Règle** : aucune reconstruction parallèle des catégories dans les scripts d'analyse ; compatibilité `add_feries.py` conservée.

## D9 — Paramètres de couverture (2026-12-06)
- **Définitif** : paramètres centralisés dans `src/periph/config.py`, surchargeables en ligne de commande.
- **Définitif** : couverture temporelle d'une période = heures réseau valides / heures attendues, calculée
  directement à chaque maille (plus de propagation de l'incomplétude jour → semaine → mois → année).
- **Définitif** : distinguer couverture spatiale, couverture temporelle, observations disponibles et attendues.
- **Définitif** : aucune imputation (`ENABLE_IMPUTATION = False`).
  → **Révisé par D12 (2026-12-06)** pour le pipeline de prévision uniquement ; reste valable pour les analyses
  statistiques (`analyse_statistique.py`).
- **Définitif** : le dénominateur spatial futur sera un panel fixe de capteurs observables déterminé uniquement sur
  les données d'entraînement ; il n'est pas sélectionné automatiquement. Il peut être fourni explicitement ; à défaut,
  dénominateur théorique (tous les tronçons du périmètre), signalé dans les rapports.
- **Définitif** : conventions de changement d'heure inchangées.
  → Diagnostic réalisé, voir D16 (correction validée et appliquée le 2026-12-06).
- **Provisoire** : `MIN_COVERAGE_SPATIAL = 0.80`, `MIN_COVERAGE_DAY = 0.90`, `MIN_COVERAGE_WEEK = 0.90`,
  `MIN_COVERAGE_MONTH = 0.90`, `MIN_COVERAGE_YEAR = 0.90`.

## D10 — Analyse des corrélations spatiales (2026-12-06)
- **Définitif** : script indépendant `analyse_correlations_spatiales.py` ; variable `k`, arcs ouverts, k valide ;
  PI et PE traités séparément, jamais de matrice mélangeant les deux sens.
- **Définitif** : ordre physique déterminé par le chaînage nœud aval → nœud amont (`arcs.csv`), jamais par l'ordre des `iu_ac`.
- **Définitif** : doublons `(iu_ac, t_1h)` identiques réduits à une observation ; clés contradictoires exclues et comptées.
- **Définitif** : corrélations sur observations simultanément disponibles par paire ; jamais de remplacement par 0.
- **Définitif** : décalages temporels effectués sur les horodates réelles.
- **Provisoire** : `MIN_COMMON_HOURS = 500`.

## D11 — Séparation temporelle du pipeline de prévision (2026-12-06) — définitif
- **Décision** : 2020-2025 = périmètre de développement ; 2026 intégralement réservé au backtest final.
- **Règle** : 2026 n'intervient dans aucune sélection, calibration, reconstruction, normalisation, entraînement,
  validation ni optimisation. Tous les découpages sont chronologiques (plis à fenêtre croissante).
- **Mise en œuvre** : lignes 2026 retirées dès l'ingestion (seul leur nombre est conservé), plis débordant sur 2026
  refusés à la validation de la configuration, contrôle `assert_development_only` sur observations et datasets,
  backtest soumis à double autorisation (`periods.backtest_enabled` + `--confirm-final-backtest`).

## D12 — Reconstruction des interruptions courtes (2026-12-06) — provisoire
- **Contexte** : D9 excluait toute imputation. L'évaluation par masquage (échantillon 2024) donne une erreur
  d'environ 1,3-1,4 point de `k` pour la méthode par voisins, y compris pour des interruptions de 24 h.
- **Décision** : le pipeline de prévision reconstruit les interruptions d'au plus `reconstruction.max_gap_hours`
  = 24 h (**provisoire**, configurable ; ce n'est pas un optimum démontré). D9 reste valable pour les analyses.
- **Règles** :
  - chaque valeur porte son origine (observée, méthode de reconstruction, manquante) ;
  - aucune cible reconstruite ne sert à l'évaluation ; exclues de l'entraînement par défaut
    (`dataset.train_on_reconstructed_targets: false`) ;
  - paramètres (profil, coefficients de voisinage) ajustés sur la seule période de préparation (avant toute
    validation) : aucun ajustement sur la validation ni le backtest ;
  - une interruption contenant une fermeture n'est jamais reconstruite.
- **Deux reconstructions distinctes** :
  - *historique hors ligne* (`k_offline`) : interruption dont la durée totale ≤ seuil (connue a posteriori),
    interpolation avant/après autorisée ; ne sert qu'aux cibles si l'option est activée, jamais aux variables ;
  - *conditions réelles* (`k_causal`) : seules les méthodes causales (voisins à la même heure, contexte passé
    amorti) ; éligibilité selon l'ancienneté de la dernière observation (≤ seuil), seule information connue à
    l'émission. Seule cette série alimente les variables explicatives (`dataset.input_series: causal`).
- **Changement par rapport à l'implémentation antérieure** : seuil unique de 24 h au lieu de la catégorie
  « courte » (≤ 3 h) ; interruptions tronquées par le bord de la grille non reconstruites hors ligne.

## D13 — Sélection des tronçons cibles (2026-12-06) — provisoire
- **Décision** : seuil `selection.min_valid_coverage` = 0,80 (**provisoire**, configurable), calculé sur la seule
  période de préparation (début du premier entraînement → début de la première validation).
- **Dénominateur** : heures théoriquement attendues de la période (fermetures et heures sans ligne comprises).
  Numérateur : observations réelles valides (ouvert, `k` numérique dans les bornes). Les valeurs reconstruites ne
  comptent jamais. La table publie aussi heures présentes, fermetures, couverture hors fermetures, et la
  reconstruction publie par tronçon les heures reconstruites (hors ligne / causal) sur la même période.
- **Vérification des chiffres antérieurs** : « 140 tronçons retenus, 23 jamais mesurés » proviennent de la
  configuration d'échantillon (préparation = janvier → septembre 2024, 6 575 h), pas de l'année 2024 entière ni de
  la configuration complète. Les 23 tronçons ont des lignes (6 482 h présentes) mais **aucune valeur valide** :
  motif `no_valid_in_fit_period` (distinct de `never_observed_in_fit_period`). 4 tronçons sont sous le seuil.
  Chiffres sur la période de préparation complète (2020-2023) : à produire par `python -m periph run --steps prepare`.
- **Règle** : aucun tronçon n'est supprimé des données ; les non-retenus restent des entrées spatiales.

## D14 — Voisinage spatial (2026-12-06) — provisoire
- **Décision** : 4 voisins amont et 4 voisins aval (`spatial.max_neighbour_distance: 4`, au lieu de 3), selon la
  topologie réelle de chaque anneau (D10). Profondeur suggérée par `spatial_analysis` : 4 pour PI et PE.
- **À évaluer** : comparaison des performances prédictives pour d'autres profondeurs ; 4 n'est pas un optimum.

## D15 — Horizons de prévision (2026-12-06)
- **Décision** : quatre scénarios : H+1, H+3, H+24 (glissants : une émission par heure, horizon fixe) et journée du
  lendemain (`day_ahead` : une émission par jour pour toutes les heures calendaires du jour J, horizon variable).
- **Règle** : toutes les variables observées sont calculées à l'instant d'ancrage = dernière heure close à
  l'émission, jamais relativement à la seule cible (testé).
- **Paramètre à décider** : heure d'émission de `day_ahead` (`issue_hour_local`, `issue_day_offset`). Valeur
  actuelle : minuit entre J-1 et J (h = 1 à 24). Exemple : la veille à 18 h → h = 7 à 30.
- → **Mis en pause par D18 (2026-12-06)** : implémentation conservée et testée (groupe d'étapes `hourly`),
  datasets complets non construits.

## D16 — Fuseau horaire de `t_1h` (2026-12-06) — validé, correction appliquée
- **Diagnostic** : `diagnostic_fuseau_horaire.py` → `reports/diagnostic_fuseau_horaire/rapport_fuseau_horaire.md`.
- **Constats** : horodates naïves `YYYY-MM-DD HH:MM:SS` sans fuseau ; métadonnée de l'historique « Fuseau horaire
  Europe Paris - Berlin UTC +1 » ; profils horaires non décalés aux changements d'heure (comme aux dates placebo),
  ce qu'exclurait une horloge à décalage fixe ; 24 créneaux par jour toute l'année, les créneaux impossibles étant
  présents mais vides (printemps : t_1h 02:00 et 03:00 ; automne : t_1h 03:00).
- **Conclusion proposée** : heure légale de Paris (`Europe/Paris`), fin d'intervalle — conventions actuelles
  confirmées.
- **Correction proposée (non appliquée)** : l'ingestion teste l'ambiguïté sur la fin d'intervalle (t_1h) au lieu
  du début ; elle exclut 839 valeurs valides (t_1h 02:00 en automne, heure réelle non ambiguë) et ne devrait
  exclure que des lignes vides si l'on localise le début (t_1h − 1 h).
- **Validation (2026-12-06)** : heure légale de Paris (`Europe/Paris`), `t_1h` = fin d'intervalle, retenue comme
  convention de travail (indices convergents ; notice officielle complète non consultée).
- **Correction appliquée** (`ingestion.parse_interval_start`) : l'heure locale naïve localisée est le DÉBUT
  d'intervalle (t_1h − 1 h). Ambiguïté testée sur ce début : en automne seul t_1h 03:00 (début 02:00 répété,
  toujours vide) est rejeté ; t_1h 02:00 (839 valeurs) est conservé. Une ligne est rejetée comme inexistante si
  son début OU sa fin tombe dans l'heure sautée : au printemps, t_1h 02:00 et 03:00 (toujours vides) restent
  exclus ; aucun créneau impossible ne devient une observation valide.
- **Tests de non-régression** : t_1h 02:00 d'automne conservé et daté 23:00 UTC la veille ; t_1h 03:00
  d'automne ambigu (rejeté avec `drop`, daté 00:00 UTC avec `assume_dst`) ; créneaux impossibles du printemps
  rejetés ; une journée complète de changement d'heure au format source ne produit aucun doublon UTC ;
  générateur synthétique aligné sur la source (t_1h = heure murale du début + 1 h).
- **Effet attendu sur les artefacts** : l'étape `ingest` (et l'aval) est rejouée automatiquement (empreinte du
  code) ; jusqu'à 839 valeurs de k supplémentaires (t_1h 02:00 d'automne) ; les motifs
  `dst_ambiguous_local_time` (t_1h 03:00 d'automne) et `dst_nonexistent_local_time` (t_1h 02:00 et 03:00 du
  printemps) ne portent plus que sur des lignes sans valeur selon le diagnostic.

## D17 — Années 2020-2021 (2026-12-06) — à mesurer
- **Décision** : ne pas exclure 2020-2021 sans mesure. Comparer un entraînement incluant 2020-2021 et un
  entraînement débutant en 2022, sur les mêmes plis et les mêmes observations d'évaluation.
- **Mise en œuvre** : `training.start_date` relève le début d'entraînement des plis sans modifier la préparation
  ni les datasets (cache réutilisé, jeux d'évaluation identiques par construction) ;
  `configs/experiments/train_from_2022.yaml`. Comparaison non encore lancée.

## D18 — Réorientation : prévision annuelle hebdomadaire révisée chaque semaine (2026-12-06) — définitif
- **Décision** : la maille principale de prévision devient la **semaine ISO** ; la cible est le taux
  d'occupation moyen hebdomadaire `k`. La prévision est désagrégée en jours, en heures et en tronçons.
- **Trois stratégies comparées** : A (prévision annuelle initiale émise avant l'année, figée, jamais écrasée,
  référence), B (A corrigée chaque semaine, dépendante de A), C (nouvelle prévision indépendante chaque semaine).
- **Scénarios H+1, H+3, H+24, `day_ahead` (D15)** : en pause ; code et tests conservés (groupe `hourly`), retirés du
  groupe `all` ; leurs datasets complets ne sont pas construits.
- **Conservés provisoirement** : reconstruction ≤ 24 h (D12), sélection 0,80 (D13), 4 + 4 voisins (D14),
  comparaison d'historiques 2020 / 2022 (D17), distinction reconstruction historique / causale (D12).
- 2026 reste intégralement réservé au backtest final (D11) : ses observations pourront y être révélées
  progressivement pour alimenter B et C, jamais pour choisir une méthode ou un paramètre ; toutes les règles de
  révision seront figées avant.

## D19 — Agrégations hebdomadaires et calendrier d'émission (2026-12-06) — provisoire
- **Moyennes** : moyenne arithmétique de `k` sur les cellules (tronçon, heure) valides de la période ; jamais de
  somme de taux. `k_mean_observed` (observations réelles, seule vérité terrain) et `k_mean_with_reconstructed`
  (avec reconstructions hors ligne D12) publiés séparément ; cible d'entraînement `weekly_forecast.target_series`
  = `observed` par défaut.
- **Couvertures** (directes à chaque maille, D9) : `cell_coverage` (cellules observées / attendues),
  `temporal_coverage` (heures valides / heures attendues ; cercle : heure où ≥ `min_spatial_coverage` des tronçons
  sont observés), `spatial_coverage` (part des tronçons dont la couverture de la période atteint le seuil).
  Heures attendues = heures locales réelles (167 / 168 / 169 par semaine). Seuils provisoires :
  semaine 0,90, jour 0,90, profil horaire 0,95, comparaison réel / prévision 0,90, spatial 0,80.
  Les semaines insuffisamment couvertes sont exclues de l'entraînement ; aucune semaine n'est reconstruite.
- **Semaines ISO** : identifiées par (année ISO, n° de semaine), lundi → dimanche ; une semaine chevauchant deux
  années civiles appartient à l'année ISO de son jeudi ; années de 53 semaines gérées par la position relative
  `year_fraction` ; `same_week` : semaine 53 → semaine 52 si absente de l'historique. Catégorie D8 unique par
  semaine (contrôlée) et indicateur journalier de vacances effectives conservé.
- **Variables calendaires hebdomadaires** (connues à l'avance) : catégorie de vacances, jours de vacances
  effectives, fériés (total, en semaine, en week-end, lundi/vendredi, mardi-jeudi), ponts, ponts scolaires,
  rentrée, mois (du jeudi), jours dans le premier mois, chevauchement d'années, heures attendues.
- **Émission (provisoire, à valider)** : hebdomadaire le lundi à 6 h ; date limite des données = minuit du jour
  d'émission (`data_latency_days = 1`, hypothèse J-1 à vérifier ; `publication_hour_local` configurable) ;
  prévision initiale le dimanche précédant la semaine ISO 1 ; horizon des révisions = toute l'année restante
  (`revision_horizon_weeks: null`, hypothèse de travail). Horizon h = 1 : semaine qui suit immédiatement le
  dernier jour disponible. Cibles = semaines sans aucune observation disponible.

## D20 — Désagrégation et cohérence des niveaux (2026-12-06) — provisoire
- **Chaîne** : k(h, s) = L(unité, semaine) × c_jour(unité, jour) × p(s, jour) × c_heure(s, h).
- **Coefficient journalier** = moyenne du jour / moyenne de la semaine (même unité, observations réelles),
  normalisé par semaine : Σ n_j c_j / Σ n_j = 1 (n_j = heures locales du jour).
- **Profil horaire** = k horaire / moyenne du jour, par tronçon ; heure = heure locale du début d'intervalle
  (D16) ; jour de 23 h sans heure 2, jour de 25 h avec deux heures 2 de même coefficient ; normalisé par
  (tronçon, jour) : moyenne sur les heures réelles du jour = 1.
- **Part spatiale** (approche `ring`) = moyenne du tronçon / moyenne du cercle ; normalisée : moyenne
  équipondérée des parts des tronçons sélectionnés d'un cercle = 1 (le niveau d'un cercle est la moyenne
  équipondérée de ses tronçons). Une part décrit un niveau relatif habituel, pas une relation causale.
- **Repli hiérarchique** (niveaux configurables, du plus spécifique au plus général, effectif minimal) ; un
  profil horaire n'est jamais assemblé à partir de niveaux différents. Ordres par défaut, à évaluer :
  journalier [tronçon × type de jour × catégorie] → [sens × type de jour × catégorie] → [sens × type de jour ×
  vacances effectives] → [sens × type de jour] → [type de jour] ; horaire [tronçon × type de jour × vacances
  effectives] → [tronçon × type de jour] → [sens × type de jour × vacances] → [sens × type de jour] → général ;
  spatial [tronçon × type de jour × vacances] → [tronçon × type de jour] → [tronçon]. Type de jour = jour de
  semaine ou `holiday` (férié prioritaire). Mois et saison disponibles comme clés, non imposés.
- **Ajustement** : sur les seules données antérieures à la date limite de la prévision initiale de l'année
  cible ; figés pour l'année et **partagés par A, B et C** (isole la valeur ajoutée de la prévision hebdomadaire ;
  actualisation ultérieure possible).
- **Bornes** : k horaire hors [0, 100] ramené à la borne, excédent réparti sur les heures libres du même jour
  (moyenne journalière conservée) ; jour dont la moyenne sort des bornes signalé.
- **Contrôles automatisés** : horaire → journalier, journalier → hebdomadaire, tronçons → cercle (écarts ~1e-14
  sur données synthétiques), bornes.
- **Approches spatiales** `ring` et `segment` implémentées toutes deux ; aucune n'est retenue sans comparaison.

## D21 — Méthodes initiales des stratégies (2026-12-06) — provisoire
- **A (références simples)** : moyenne historique (52 dernières semaines), même semaine des 2 dernières années,
  profil saisonnier (niveau annuel + Fourier 4 harmoniques), profil saisonnier + calendrier, profil saisonnier +
  calendrier + tendance linéaire. Régressions ridge par unité sur log(k) ; niveau annuel en sauts pénalisés (une
  année sans données reprend le niveau de la précédente). Référence : `seasonal_calendar`.
- **B** : corrections additive et multiplicative ; fenêtres 1, 2, 4, 8, 12 semaines ; pondération uniforme ou
  exponentielle (demi-vie 2) ; atténuation avec l'horizon (demi-vie 8) ; comparaisons appariées sur les mêmes
  tronçons et heures valides ; corrections calculées sur les semaines complètes de l'année cible uniquement.
  Base : `seasonal_calendar`. Aucune fenêtre ni méthode retenue sans évaluation.
- **C** : même régression réajustée sur toutes les semaines disponibles (année cible incluse) tous les
  `retrain_every_weeks` = 4 ; anomalie récente (4 semaines, atténuation demi-vie 4) actualisée à chaque
  émission, sans réentraînement. Variante sans anomalie conservée.
- **Historique** : 2020 → par défaut ; `configs/experiments/weekly_history_from_2022.yaml` pour la comparaison
  D17 (les confinements 2020-2021 peuvent fausser la saisonnalité estimée).
- Aucune dépendance lourde ; régressions, séries temporelles et gradient boosting pourront s'ajouter via
  `WeeklyModel`.

## D22 — Versions, validation chronologique et évaluation (2026-12-06)
- **Versions** (définitif) : chaque prévision porte stratégie, méthode, approche, unité, granularités, cible,
  émission (UTC et locale), date limite des données, horizon, délai, version du modèle, version de la
  configuration, version des profils, date d'entraînement, exécution. Stockage Parquet en ajout seul, un fichier
  par (stratégie, approche, émission) ; écrasement refusé. Requêtes : prévision initiale, dernière version à une
  date, versions d'une cible, version à un horizon. Versions hebdomadaires stockées ; mailles journalière et
  horaire déduites exactement des facteurs de forme figés.
- **Validation** (provisoire) : simulation des émissions sur les années ISO 2024 et 2025 (préparation D13 ajustée
  sur 2020-2023, cohérent avec les plis existants) ; validation de la configuration refusant toute année
  débordant sur 2026.
- **Évaluation** : MAE, RMSE, biais en points de k ; hebdomadaire apparié (même ensemble de cellules valides),
  journalier et horaire par tronçon sur des cellules communes à toutes les prévisions comparées ; par horizon,
  catégorie de vacances, classe de congestion, sens ; gain relatif face à la prévision initiale de référence ;
  révisions successives (amplitude, stabilité, part améliorée / dégradée). Décomposition : oracle
  hebdomadaire (erreur des seuls coefficients journaliers, parts et profils) et oracle journalier (erreur des
  seuls profils horaires).

---

## Questions ouvertes
- ~~Validation du diagnostic de fuseau horaire et de la correction de l'ingestion (D16)~~ : validée et appliquée.
- Heure d'émission de la prévision du lendemain (D15) — en pause (D18).
- Seuils provisoires à évaluer : reconstruction 24 h (D12), couverture 0,80 (D13), profondeur 4 (D14).
- Inclusion de 2020-2021 dans l'entraînement (D17) et dans l'historique hebdomadaire (D21).
- Calendrier d'émission et délai de publication réel des données (hypothèse J-1, D19).
- Horizon des révisions : toute l'année restante ou horizon plus court (D19).
- Approche spatiale `ring` ou `segment` ; ordre et seuils des niveaux de repli (D20).
- Choix des méthodes A, des corrections B (méthode, fenêtre, pondération, atténuation) et de la fréquence de
  réentraînement de C (D21), après évaluation sur 2024-2025 uniquement.
- ~~Fuseau horaire de `t_1h`~~ : diagnostiqué (D16). ~~Horizon de prévision~~ : D15.
  ~~Taux de complétude par tronçon~~ : publié par les étapes `panel` et `selection` (D13).
