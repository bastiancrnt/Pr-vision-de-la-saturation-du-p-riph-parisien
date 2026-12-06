# Analyse exploratoire du trafic du périphérique parisien

**Historique disponible :** 2020–2025  
**Période principale d'analyse :** 2022–2025  
**Cible :** taux d'occupation horaire `k`  
**Statut :** rapport intermédiaire, avant validation prédictive

## 1. Synthèse

L'analyse met en évidence une saisonnalité annuelle marquée, une structure hebdomadaire récurrente et des profils horaires relativement stables. Ces observations motivent une prévision hiérarchique : estimation du niveau hebdomadaire, désagrégation journalière, horaire puis spatiale. Cette architecture reste une hypothèse à comparer à des modèles directs par backtesting.

Les principaux obstacles sont la disponibilité hétérogène des capteurs, les doublons potentiels, la sélection des périodes complètes et une anomalie de jointure calendaire.

## 2. Constitution des données

Source : données historiques de comptage routier de Paris Data. Le filtrage conserve les libellés `PI_` et `PE_`, hors bretelles.

| Indicateur | Valeur |
|---|---:|
| Observations initiales | 174 265 105 |
| Observations conservées | 8 802 904 |
| Part conservée | 5,05 % |
| Tronçons PI | 82 |
| Tronçons PE | 85 |
| Total | 167 |
| Lignes rejetées à l'extraction | 0 |
| Taille Parquet | 37 741 846 octets (36 Mio) |
| Durée d'extraction | 151,8 s |

Fichier consolidé : `data/periph_2020_2025.parquet`. L'extraction ne constitue pas un nettoyage : les valeurs manquantes, états et doublons éventuels sont conservés.

Les années 2020 et 2021 sont conservées dans la base mais écartées des graphiques principaux en raison du contexte sanitaire atypique. Leur utilité pour l'entraînement reste à tester.

### 2.1. Variable cible

Le taux d'occupation `k` mesure la proportion du temps pendant laquelle le capteur est occupé. Le débit `q` (véhicules par heure) peut diminuer en situation de forte congestion : il n'est donc pas une mesure monotone de saturation. La cible continue `k` est privilégiée ; une classification de la congestion pourra être dérivée ultérieurement.

### 2.2. Conventions temporelles

Le champ `t_1h` représente la fin de l'intervalle horaire. Les regroupements calendaires doivent utiliser le début de l'intervalle (décalage d'une heure). Les semaines doivent être identifiées par le couple année ISO / semaine ISO. Les changements d'heure et les semaines partielles nécessitent un traitement explicite. Les horodatages historiques sont naïfs ; leur interprétation ne doit pas être modifiée sans vérification.

## 3. Qualité des données

### 3.1. Couverture temporelle

Les graphiques de qualité précédemment étudiés indiquent une couverture journalière généralement comprise entre 75 et 86 %, avec des interruptions ponctuelles. La couverture nocturne paraît légèrement inférieure à celle des heures diurnes (environ 77–78 % contre 80–82 %).

| Période | Observation à vérifier sur les données numériques |
|---|---|
| Mars 2022 | Forte diminution de couverture |
| Décembre 2023 | Couverture apparente supérieure à 100 %, jusqu'à environ 160 % |
| Mars 2024 | Dégradation ponctuelle |
| Novembre 2024 | Interruption importante |
| Avril 2025 | Dégradation ponctuelle |

Une couverture supérieure à 100 % est incompatible avec un comptage de couples tronçon-heure uniques rapporté à une grille théorique correctement définie. Les doublons sont une hypothèse, non une cause démontrée.

### 3.2. Couverture spatiale

Environ 23 tronçons apparaissent sans couverture valide sur les graphiques. La majorité des autres dépasse 90 %, avec quelques tronçons intermédiaires. Le nombre de tronçons valides simultanément se concentre autour de 135–144 ; environ 1 500 heures apparaissent sans mesure valide. Ces chiffres sont des lectures approximatives des graphiques, à confirmer.

Une moyenne réseau calculée sur un panel variable peut être biaisée si les tronçons disponibles changent. Il est proposé de tester un panel spatial stable et de comparer ses agrégats à ceux du réseau disponible. Aucun seuil de sélection n'est arrêté.

### 3.3. Typologie et traitements envisagés

| Anomalie | Traitement à évaluer |
|---|---|
| Capteur structurellement absent | Exclusion du panel observable ou estimation séparée |
| Interruption ponctuelle | Conservation du masque de disponibilité ; imputation seulement si justifiée |
| Interruption collective | Exclusion ou traitement spécifique |
| Tronçon fermé | Distinction entre fermeture et congestion |
| Doublon | Analyse des clés et des conflits avant déduplication |
| Valeur manquante | Ne jamais remplacer automatiquement par zéro |

Les clés doivent reposer sur `iu_ac` et l'horodatage, plutôt que sur le libellé. L'état du trafic, dérivé de la mesure de congestion, ne doit pas être utilisé comme prédicteur contemporain de la cible. Les dates de disponibilité du fichier récent nécessitent également une clarification avant tout filtrage automatique : elles semblaient incompatibles avec les dates de mesure observées.

## 4. Profils horaires

### 4.1. Profil absolu

Le profil moyen présente un creux nocturne, une montée rapide le matin, un plateau en milieu de journée et un pic principal vers 17–18 h. Les graphiques précédents suggèrent un minimum autour de 3 % et un maximum global autour de 24–25 %. Ces ordres de grandeur sont indicatifs.

Les profils 2022–2025 présentent des formes proches. Le mardi possède un pic matinal marqué ; le vendredi présente un pic matinal moins important et une circulation plus soutenue en milieu de journée. Les week-ends ont une montée plus tardive et davantage de circulation nocturne. Un profil unique pour tous les jours serait insuffisant.

### 4.2. Profil normalisé

$$C_{j,h}=\frac{k_{j,h}}{\overline{k_j}}$$

La normalisation sépare le niveau journalier de la forme horaire. Les profils interannuels, notamment ceux du mardi, paraissent particulièrement proches. Des différences saisonnières subsistent, notamment en août et pendant certaines nuits estivales.

**Hypothèse à tester :** un profil horaire par jour de semaine constitue une baseline pertinente ; l'ajout du mois, du statut férié ou des vacances doit être justifié hors échantillon.

## 5. Profils journaliers

### 5.1. Profil absolu et normalisé

| Jour | Occupation moyenne approximative | Coefficient normalisé approximatif |
|---|---:|---:|
| Lundi | 14,3 % | 0,968 |
| Mardi | 15,4 % | 1,050 |
| Mercredi | 15,9 % | 1,073 |
| Jeudi | 15,8 % | 1,083 |
| Vendredi | 15,8 % | 1,075 |
| Samedi | 13,3 % | 0,916 |
| Dimanche | 11,9 % | 0,836 |

Valeurs lues sur les graphiques, non coefficients définitifs d'entraînement.

$$C_{s,j}=\frac{\overline{k_{s,j}}}{\overline{k_s}}$$

La circulation augmente du lundi au mardi, reste élevée jusqu'au vendredi et diminue le week-end. Le dimanche est environ 25 % moins chargé que le mercredi en moyenne absolue. La normalisation confirme une structure récurrente entre années, malgré des différences le lundi et le week-end.

### 5.2. Dispersion et sélection

Les bandes P25–P75 et P10–P90 décrivent la dispersion empirique, non des intervalles de confiance sur la moyenne. Le profil absolu utilise 1 142 observations journalières contre 441 pour le profil normalisé, soit 38,6 % de l'échantillon absolu. Si seules des semaines complètes sont retenues, cela correspond à 63 semaines. La règle exacte de sélection et son biais potentiel doivent être vérifiés.

## 6. Saisonnalité hebdomadaire

| Semaines ISO approximatives | Structure observée |
|---|---|
| 1–5 | Reprise après les fêtes |
| 6–20 | Fluctuations intermédiaires |
| 21–27 | Niveau généralement élevé |
| 28–34 | Baisse estivale |
| 32–33 | Minimum annuel, environ 8–10 % |
| 35–38 | Reprise rapide |
| 39–50 | Niveau relativement élevé |
| 51–52 | Baisse de fin d'année |

Les semaines les plus chargées atteignent généralement 15–17 %, parfois davantage. La saisonnalité estivale est particulièrement reproductible. Chaque numéro de semaine ne dispose toutefois que d'environ quatre observations annuelles : les quantiles et coefficients indépendants sont fragiles. Un lissage ou une régularisation est à envisager.

Les courbes PI et PE sont presque superposées à la maille hebdomadaire. Cela suggère un niveau commun, sans démontrer l'identité des profils horaires ou locaux. Il faudra quantifier corrélation, biais et erreurs entre sens.

Anomalies d'affichage : tri lexicographique des semaines ; graphique normalisé annuel vide ; années ISO 2021 et 2026 aux frontières de la période civile. Les semaines partielles doivent être identifiées.

## 7. Saisonnalité mensuelle

| Mois | Médiane approximative de l'occupation | Coefficient indicatif |
|---|---:|---:|
| Janvier | 13,43 % | 0,91 |
| Février | 15,03 % | 1,02 |
| Mars | 15,04 % | 1,02 |
| Avril | 14,75 % | 1,00 |
| Mai | 14,95 % | 1,01 |
| Juin | 16,54 % | 1,12 |
| Juillet | 13,97 % | 0,95 |
| Août | 10,61 % | 0,72 |
| Septembre | 15,38 % | 1,04 |
| Octobre | 15,91 % | 1,08 |
| Novembre | 15,20 % | 1,03 |
| Décembre | 14,61 % | 0,99 |

Coefficients indicatifs issus des médianes graphiques rapportées à leur moyenne non pondérée ; quatre observations par mois seulement.

Le pic de juin, le creux d'août et la reprise de septembre sont communs aux quatre années. Le mois peut être une variable du modèle hebdomadaire plutôt qu'un étage supplémentaire, afin d'éviter de compter deux fois la saisonnalité. Le graphique mensuel normalisé annuel est vide et le boxplot présente un tri lexicographique.

## 8. Effets calendaires

### 8.1. Jours fériés

| Statut | Effectif journalier | Médiane approximative |
|---|---:|---:|
| Férié | 22 | 12,2 % |
| Non férié | 427 | 15,3 % |
| Inconnu | 693 | 14,9 % |

L'écart brut entre les médianes fériées et non fériées est d'environ −20 %. Les lundis, mardis et vendredis fériés semblent particulièrement affectés. Le profil horaire paraît également différent, notamment par l'atténuation du pic matinal.

Les groupes fériés par jour de semaine ne comportent que deux à cinq observations ; le profil normalisé n'en contient que huit au total. Il est prématuré de fixer des coefficients spécifiques. L'écart brut n'est pas une estimation causale et doit être ajusté au jour de semaine, à la saison et à la couverture.

### 8.2. Vacances scolaires

| Catégorie | Effectif | Médiane approximative |
|---|---:|---:|
| Hors vacances | 234 | 15,1 % |
| Pré-vacances | 41 | 15,7 % |
| Première semaine | 17 | 16,0 % |
| Vacances | 44 | 14,5 % |
| Fin de vacances | 44 | 15,2 % |
| Rentrée | 69 | 14,7 % |
| Inconnu | 693 | 14,9 % |

Les distributions des vacances courtes (215 observations regroupées) et des périodes normales se recouvrent largement. Aucun effet systématique de baisse n'est établi. Les vacances estivales doivent être distinguées des vacances courtes, compte tenu du creux saisonnier marqué.

Comparer des journées de même jour de semaine, saison proche, statut férié et couverture comparables. Tester les ponts, veilles et lendemains de jours fériés.

### 8.3. Anomalie de jointure

Le calendrier est annoncé comme couvrant sept ans. Pourtant, 693 journées sur 1 142 (60,7 %) sont inconnues pour les deux variables calendaires ; seules 449 sont renseignées. Dans l'échantillon normalisé, 276 sur 441 sont inconnues (62,6 %).

Le nombre identique de statuts inconnus suggère un problème commun de jointure ou de traitement, sans prouver que les dates concernées sont identiques. Vérifier :

- Bornes et exhaustivité quotidienne du calendrier effectivement chargé.
- Types, formats et normalisation des clés de date, notamment `jj/mm/aaaa`.
- Unicité de la clé calendaire et cardinalité de la jointure.
- Dates non appariées par année et mois, avec exemples de clés de chaque table.
- Distinction entre absence de correspondance et valeur calendaire manquante.
- Cohérence du décalage d'une heure et des dates locales.

Cette anomalie bloque la validation des effets calendaires. Ne pas convertir les statuts inconnus en jours ordinaires.

## 9. Architecture de prévision candidate

```mermaid
flowchart TD
    A[Prévision du niveau hebdomadaire] --> B[Désagrégation journalière]
    B --> C[Désagrégation horaire]
    C --> D[Désagrégation spatiale]
    D --> E[Occupation par tronçon et heure]
```

$$\widehat K_{s,j}=\widehat K_s C_{s,j}$$

$$\widehat K_{s,j,h}=\widehat K_{s,j} C_{s,j,h}$$

Pour conserver les moyennes avec des pondérations uniformes, les coefficients doivent satisfaire :

$$\frac{1}{7}\sum_{j=1}^7 C_{s,j}=1$$

$$\frac{1}{24}\sum_{h=0}^{23} C_{s,j,h}=1$$

Ces relations supposent des semaines et journées complètes de durée standard. Adapter les pondérations aux conventions d'agrégation et aux changements d'heure. Les corrections calendaires doivent être renormalisées conjointement si le niveau hebdomadaire les intègre déjà. Les prévisions finales doivent rester physiquement plausibles (0–100 %).

La désagrégation spatiale reste à définir après étude des tronçons. Un modèle multiplicatif unique n'est pas encore validé.

## 10. Variables candidates

| Variable | Maille | Priorité proposée |
|---|---|---|
| Historique de `k`, tendance | Hebdomadaire | Très forte |
| Saisonnalité annuelle, mois, semaine ISO | Hebdomadaire | Forte |
| Jour de semaine | Journalière | Très forte |
| Heure | Horaire | Très forte |
| Fériés, ponts | Journalière / horaire | Forte, à valider |
| Vacances estivales | Hebdomadaire | Forte |
| Vacances courtes | Journalière | À confirmer |
| Météo | Journalière / horaire | À étudier |
| Travaux RER, métro, grèves | Journalière / horaire | À étudier |
| Travaux routiers, événements | Spatiale / temporelle | À étudier |
| Sens et identifiant de tronçon | Spatiale | Très forte |
| Changements de réglementation | Temporelle / spatiale | À étudier |

Les perturbations des transports collectifs pourraient entraîner un report modal, mais cet effet n'a pas été démontré. Toute variable externe doit être disponible à la date d'émission de la prévision. L'horizon opérationnel doit tenir compte du délai de publication des mesures.

## 11. Validation expérimentale

Comparer quatre approches sur des fenêtres chronologiques hors entraînement :

1. Baseline naïve : dernière période comparable disponible.
2. Baseline saisonnière : profils historiques calendaires.
3. Modèle hiérarchique : niveau hebdomadaire puis désagrégations.
4. Modèle direct horaire : par exemple LightGBM.

Mesures : MAE, RMSE, biais, erreurs aux heures de pointe, résultats par sens et tronçon. Les profils et coefficients doivent être estimés uniquement sur les données d'entraînement de chaque fenêtre. Évaluer séparément l'erreur du niveau hebdomadaire et celle de la désagrégation, notamment en reconstruisant les journées à partir d'un niveau hebdomadaire observé (diagnostic oracle, non performance opérationnelle).

Tester la stabilité des profils par dispersion, coefficient de variation, quantiles et erreurs de reconstruction hors échantillon. Comparer les résultats sur un panel fixe et sur les capteurs disponibles. Vérifier les ruptures structurelles et les biais liés aux périodes exclues.

## 12. Plan de travail

- [x] Extraction et consolidation historique.
- [x] Première analyse de qualité.
- [x] Exploration horaire, journalière, hebdomadaire et mensuelle.
- [x] Première exploration des effets calendaires.
- [ ] Diagnostiquer et corriger la jointure calendaire.
- [ ] Corriger les graphiques normalisés annuels et le tri numérique.
- [ ] Auditer les doublons et les interruptions.
- [ ] Étudier la couverture et les profils par tronçon.
- [ ] Définir les règles de nettoyage et de complétude.
- [ ] Quantifier les facteurs explicatifs et la stabilité des profils.
- [ ] Fixer l'horizon et la granularité opérationnels.
- [ ] Construire les baselines et le modèle hiérarchique.
- [ ] Comparer au modèle direct et réaliser le backtesting.
- [ ] Déployer l'application.

Les cases cochées indiquent une exploration réalisée, pas une validation définitive. Les décisions de modélisation et de nettoyage doivent être validées avant inscription dans `DECISIONS.md`.

## 13. Valorisation professionnelle

**Ligne CV proposée :** Extraction et consolidation de 174 millions de mesures de trafic routier, constitution d'une base historique de 8,8 millions d'observations et analyse statistique multiscalaire de la congestion du périphérique parisien en vue d'une modélisation prédictive hiérarchique.

Questions d'entretien :

- Pourquoi privilégier le taux d'occupation au débit ? Le débit peut diminuer lorsque la congestion augmente.
- Pourquoi tester une architecture hiérarchique ? Les profils normalisés semblent stables, ce qui pourrait permettre de dissocier niveau et répartition temporelle.
- Comment limiter le biais des données manquantes ? Distinguer les causes d'indisponibilité, contrôler la couverture et comparer des panels spatiaux stables.

## 14. Conclusion et limites

La structure temporelle observée justifie l'expérimentation d'un modèle hiérarchique, sans établir sa supériorité prédictive. Les profils horaires et journaliers semblent plus stables que les niveaux absolus ; la saisonnalité annuelle est marquée. L'analyse spatiale et la correction de la jointure calendaire sont les prochaines étapes essentielles.

Ce rapport reprend les résultats d'extraction et les observations graphiques communiquées pendant le projet. Les valeurs lues visuellement, notamment les couvertures et coefficients, sont approximatives et n'ont pas été recalculées sur le Parquet pour ce rapport. Les graphiques originaux ne sont pas incorporés à ce fichier ; les tableaux en synthétisent les principaux résultats. Les hypothèses, seuils et choix de modèles ne sont pas des décisions définitives.
