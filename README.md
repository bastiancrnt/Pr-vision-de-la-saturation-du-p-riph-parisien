# Prévision du trafic sur le boulevard périphérique parisien

Prévision annuelle du taux d'occupation `k` du périphérique (anneaux intérieur `PI_` et extérieur `PE_`),
à maille hebdomadaire et révisée chaque semaine, puis désagrégée jusqu'à l'heure et au tronçon, à partir
des capteurs permanents de comptage de la Ville de Paris (open data). Trois stratégies sont comparées :
prévision initiale figée (A), prévision initiale corrigée chaque semaine (B), nouvelle prévision
indépendante chaque semaine (C) ; toutes les versions successives sont conservées.

- Décisions de projet : [`DECISIONS.md`](DECISIONS.md)
- Architecture, flux de données, règles anti-fuite, ajout d'un modèle : [`docs/pipeline.md`](docs/pipeline.md)
- Paramètres : [`configs/default.yaml`](configs/default.yaml)
- Analyse exploratoire : [`reports/RAPPORT_ANALYSE_EXPLORATOIRE.md`](reports/RAPPORT_ANALYSE_EXPLORATOIRE.md)

## Démarrage

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,report]"   # package + pytest + matplotlib, reportlab (graphiques, PDF)
python -m pytest                       # tests sur données synthétiques
python -m periph steps                 # étapes disponibles
python -m periph run --config configs/sample_2024.yaml   # vérification rapide sur 2024
python -m periph run                   # préparation + reconstruction adaptative + simulation hebdomadaire 2024-2025 (2026 exclu)
python -m periph run --steps weekly --config configs/experiments/coverage_legacy.yaml   # politique de référence D19
python -m periph run --steps hourly    # scénarios horaires H+1/H+3/H+24/day_ahead (en pause)
python diagnostic_fuseau_horaire.py    # diagnostic de la convention horaire de t_1h
```

Prérequis de données (non versionnées) : `data/periph_2020_2025.parquet` (produit par `extract_periph.py`),
`data/vacances.csv`, `arcs.csv`.

## Principes

- 2026 est réservé au backtest final : exclu dès la lecture, utilisable seulement sur double autorisation.
- Validation strictement chronologique ; tout paramètre appris l'est avant la première période de validation.
- Chaque variable a une disponibilité documentée ; des tests vérifient l'absence de fuite temporelle.
- Les observations reconstruites sont marquées et ne servent jamais de vérité terrain.
- Couverture adaptative (D23-D26) : une semaine est admissible avec ≥ 4 journées d'au moins 19 heures
  réellement observées ; ses heures manquantes sont reconstruites (interpolation, voisins spatiaux, profil
  calendaire, moyennes journalières directes) avec les seules données disponibles à la fin de la semaine.
  Trois politiques comparables : `legacy`, adaptative avec filtre d'erreur (défaut), adaptative pondérée.
- Chaque analyse ou simulation produit un rapport PDF (`rapport.pdf`), **document principal** de consultation
  (D29) : synthèse, méthodes, statistiques, toutes les figures et tous les tableaux, contrôles, paramètres,
  limites et conclusions, avec un contrôle d'exhaustivité automatique (`analysis/manifest.json`). Pour une
  exécution existante : `python -m periph analyse artifacts/runs/<id>` (analyse complète, sans recalcul des
  prévisions) ou `python -m periph rapport artifacts/runs/<id>` (PDF seul).
- Une prévision n'utilise que les observations disponibles à son émission (délai de publication configurable) ;
  aucune version n'en écrase une autre.
- Chaque exécution conserve sa configuration, la version du code et ses résultats dans `artifacts/runs/`.
