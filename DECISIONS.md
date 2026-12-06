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
- **Définitif** : le dénominateur spatial futur sera un panel fixe de capteurs observables déterminé uniquement sur
  les données d'entraînement ; il n'est pas sélectionné automatiquement. Il peut être fourni explicitement ; à défaut,
  dénominateur théorique (tous les tronçons du périmètre), signalé dans les rapports.
- **Définitif** : conventions de changement d'heure inchangées.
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

---

## Questions ouvertes
- Fuseau horaire de `t_1h` : l'API affiche `+00:00`, la notice dit « sans fuseau ». À trancher via le pic du matin
  (s'il se décale d'une heure au changement d'heure → UTC réel).
- Taux de complétude par tronçon et nature des trous : à mesurer (audit qualité).
- Horizon de prévision (H+1 ? J+1 ?) et granularité : à décider.
