# CLAUDE.md — Contexte projet pour l'agent de code

## Projet
Prévision du trafic sur le boulevard périphérique parisien à partir des données ouvertes
de la Ville de Paris (capteurs permanents de comptage routier, données horaires).
Projet portfolio de bout en bout : ingestion → qualité → modèle → API → dashboard → déploiement.

## Rôle de l'agent
- L'agent **code**. Il ne prend pas de décision d'architecture ou de modélisation.
- Les décisions sont prises ailleurs et consignées dans `DECISIONS.md`. Les respecter.
- Si une demande contredit `DECISIONS.md` ou semble mauvaise : le signaler et proposer, ne pas trancher seul.
- L’agent implémente les changements demandés à partir des décisions validées. Les audits de faisabilité sont réalisés en amont avec Gemini.

## Environnement
- Windows, PowerShell, Python dans un venv local `.venv`.
- Installer les paquets avec `python -m pip install ...` (jamais `pip` seul : `pip.exe` est bloqué par la politique Windows).
- Dépendances : pandas, requests, pyarrow (à compléter au fil du projet).

## Données
- Source : API Opendatasoft de Paris Data, jeu `comptages-routiers-permanents`
  (13 mois glissants, mis à jour à J-1) et `comptages-routiers-permanents-historique` (2010 → A-1).
- Colonnes : `iu_ac` (id du tronçon), `libelle`, `libelle_nd_amont`, `libelle_nd_aval`, `t_1h` (horodate fin d'heure),
  `q` (débit, véh/h), `k` (taux d'occupation, %), `etat_trafic`, `etat_barre`, `date_debut`, `date_fin`, géométrie.
- Périmètre : tronçons dont `libelle` commence par `PI_` (périph intérieur, 82 tronçons) ou `PE_` (périph extérieur, 85 tronçons).
  Vérifié : chaque préfixe forme un anneau fermé.

## Règles strictes
- **Ne jamais lire ni afficher le contenu brut des fichiers de `data/`** (dizaines de millions de lignes).
  Pour explorer, écrire un script qui imprime un résumé (shape, dtypes, describe, value_counts).
- **Ne jamais committer de données** : `data/`, `*.parquet`, `*.csv` sont dans `.gitignore`.
- Joindre les tables uniquement par `iu_ac`, jamais par `libelle`.
- Ne jamais utiliser `etat_trafic` comme variable explicative (dérivé de `k` → fuite de données).
- Un `q` ou `k` manquant n'est jamais remplacé par 0.

## Structure (cible, à créer progressivement)
```
data/       données brutes téléchargées (ignoré par git)
data/processed/  données nettoyées (ignoré par git)
src/periph/      package Python (ingestion, qualite, features, modeles, api)
tests/           tests pytest
notebooks/       exploration uniquement, jamais importé par src
```

## Conventions
- Code et noms de variables en anglais ou français, mais cohérents dans un même module.
- Fonctions typées, docstrings courtes.
- N’exécute pas les scripts du projet ni les tests, sauf demande explicite.
- Écris des tests automatisés uniquement si la tâche le demande.
- En fin de tâche, indique brièvement les fichiers modifiés et les changements apportés. Donne les commandes PowerShell exactes pour que je puisse vérifier moi-même, avec le résultat attendu pour chaque commande. Précise que les vérifications restent à faire.

### Rapport PDF : document principal (règle permanente, D29)
- Le PDF `rapport.pdf` à la racine du dossier de résultats est le document principal de chaque analyse,
  simulation ou campagne : il centralise statistiques, graphiques, tableaux, paramètres, méthodes, explications,
  comparaisons, diagnostics, contrôles, constats chiffrés, limites et conclusions, et doit être transmissible seul.
- Toute nouvelle analyse s'ajoute au PDF (module de section dans `periph.run_analysis.sections` ou rapport générique
  `periph.report`) : chaque PNG produit est intégré, chaque CSV est reproduit ou synthétisé, chaque analyse
  impossible est signalée avec son motif ; le manifeste d'exhaustivité doit rester conforme (tests).
- Rédaction en français, commentaires issus des résultats calculés, sans causalité inventée ; meilleures variantes
  présentées comme désignées a posteriori ; comparaisons sur des populations identiques.
- Régénération : `python -m periph analyse <dossier>` (analyse) ou `python -m periph rapport <dossier>` (PDF seul) ;
  jamais de réentraînement ni de recalcul des prévisions pour produire un rapport.

### Exploration des données et économie de tokens

Toute opération d'exploration, de diagnostic ou de calcul statistique réalisable par un programme Python doit être intégrée au programme plutôt qu'effectuée directement par l'agent.

L'agent développe les outils ; l'utilisateur les exécute ; les résultats sont ensuite analysés avec ChatGPT.

- Privilégier la détection dynamique des colonnes, des types et des modalités plutôt que leur inspection manuelle ou leur codage en dur, lorsque cela est pertinent.
- Ne pas répéter les vérifications déjà réalisées par Gemini.
- Ne pas exécuter de commandes exploratoires, sauf nécessité technique indispensable à l'implémentation.
- Ne pas exécuter les scripts ni les tests sans autorisation explicite.
- Fournir les commandes exactes permettant à l'utilisateur d'effectuer les vérifications.

L'objectif est de maximiser la reproductibilité, l'autonomie du code et l'efficacité de la consommation de tokens.
