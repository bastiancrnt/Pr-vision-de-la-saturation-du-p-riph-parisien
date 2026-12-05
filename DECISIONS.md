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

---

## Questions ouvertes
- Fuseau horaire de `t_1h` : l'API affiche `+00:00`, la notice dit « sans fuseau ». À trancher via le pic du matin
  (s'il se décale d'une heure au changement d'heure → UTC réel).
- Taux de complétude par tronçon et nature des trous : à mesurer (audit qualité).
- Horizon de prévision (H+1 ? J+1 ?) et granularité : à décider.
