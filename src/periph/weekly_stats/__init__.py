"""Campagne d'analyse statistique exploratoire de la maille hebdomadaire (prévision annuelle initiale).

Lecture seule des artefacts du pipeline et d'une exécution de référence ; aucune donnée 2026 ; aucun modèle
de production modifié. Point d'entrée : `analyse_statistique_hebdomadaire.py` (racine du dépôt).

Modules :
- `config` : configuration (YAML + surcharges) ;
- `data` : panel hebdomadaire (séries observées / reconstruites, statuts, calendrier, topologie) ;
- `tools` : outils statistiques sans dépendance lourde (corrélations, bootstrap par blocs, ACF/PACF, FDR,
  classification, bases de Fourier et splines cycliques) ;
- `profiles` : niveaux annuels, normalisations, profils saisonniers et lissages ;
- `writer` : sorties d'un bloc (CSV, figures, section du rapport) et assemblage du PDF ;
- `b0_quality` … `b6_synthesis` : un module par bloc d'analyse ;
- `runner` : orchestration (blocs indépendants, sections relues sur disque).
"""
