# CLAUDE.md — Contexte projet pour l'agent de code

## Projet
Prévision du trafic sur le boulevard périphérique parisien à partir des données ouvertes
de la Ville de Paris (capteurs permanents de comptage routier, données horaires).
Projet portfolio de bout en bout : ingestion → qualité → modèle → API → dashboard → déploiement.

## Rôle de l'agent
- L'agent **code et audite**. Il ne prend pas de décision d'architecture ou de modélisation.
- Les décisions sont prises ailleurs et consignées dans `DECISIONS.md`. Les respecter.
- Si une demande contredit `DECISIONS.md` ou semble mauvaise : le signaler et proposer, ne pas trancher seul.
- Travailler par petits changements relisibles. Expliquer brièvement chaque choix non évident.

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
data/raw/        données brutes téléchargées (ignoré par git)
data/processed/  données nettoyées (ignoré par git)
src/periph/      package Python (ingestion, qualite, features, modeles, api)
tests/           tests pytest
notebooks/       exploration uniquement, jamais importé par src
```

## Conventions
- Code et noms de variables en anglais ou français, mais cohérents dans un même module.
- Fonctions typées, docstrings courtes.
- Tout nouveau module de traitement vient avec au moins un test pytest.
