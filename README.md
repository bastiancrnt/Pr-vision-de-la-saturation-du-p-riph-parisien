# Prévision du trafic sur le boulevard périphérique parisien

Prévision du taux d'occupation horaire `k` de chacun des 167 tronçons du périphérique (anneaux intérieur
`PI_` et extérieur `PE_`), à partir des capteurs permanents de comptage de la Ville de Paris (open data).

- Décisions de projet : [`DECISIONS.md`](DECISIONS.md)
- Architecture, flux de données, règles anti-fuite, ajout d'un modèle : [`docs/pipeline.md`](docs/pipeline.md)
- Paramètres : [`configs/default.yaml`](configs/default.yaml)
- Analyse exploratoire : [`reports/RAPPORT_ANALYSE_EXPLORATOIRE.md`](reports/RAPPORT_ANALYSE_EXPLORATOIRE.md)

## Démarrage

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"      # package + pytest
python -m pytest                       # tests sur données synthétiques
python -m periph steps                 # étapes disponibles
python -m periph run --config configs/sample_2024.yaml   # vérification rapide sur 2024
python -m periph run                   # pipeline complet 2020-2025 (2026 exclu)
python diagnostic_fuseau_horaire.py    # diagnostic de la convention horaire de t_1h
```

Prérequis de données (non versionnées) : `data/periph_2020_2025.parquet` (produit par `extract_periph.py`),
`data/vacances.csv`, `arcs.csv`.

## Principes

- 2026 est réservé au backtest final : exclu dès la lecture, utilisable seulement sur double autorisation.
- Validation strictement chronologique ; tout paramètre appris l'est avant la première période de validation.
- Chaque variable a une disponibilité documentée ; des tests vérifient l'absence de fuite temporelle.
- Les observations reconstruites sont marquées et ne servent jamais de vérité terrain.
- Chaque exécution conserve sa configuration, la version du code et ses résultats dans `artifacts/runs/`.
