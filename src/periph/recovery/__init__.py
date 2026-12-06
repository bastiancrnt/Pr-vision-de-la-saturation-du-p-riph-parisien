"""Reconstruction adaptative des semaines incomplètes.

- Étude (analyse indépendante) : `analyse_reconstruction_hebdomadaire.py` à la racine du dépôt, qui compare les
  méthodes par masquage (`campaign`, `masks`, `metrics`, `report`).
- Pipeline (D24) : `adaptive.reconstruct_adaptive` réutilise les mêmes méthodes (`hourly_methods`,
  `daily_methods`) dans l'étape `weekly_reconstruction` ; chaque semaine est reconstruite avec les seules données
  disponibles à sa fin, et les paramètres sont ajustés avant la première prévision initiale simulée.
Aucun module ne modifie les artefacts de préparation (panel, sélection, topologie, calendrier).
"""
