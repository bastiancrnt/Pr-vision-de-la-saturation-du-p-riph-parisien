
# Analyse de la reconstruction hebdomadaire adaptative — rapport généré automatiquement

Mode `quick`, graine 42. Tronçons cibles : 142 ({'PE': 71, 'PI': 71}). Aucune donnée 2026 lue. Aucun seuil du pipeline modifié. Aucune interprétation n'est rédigée dans ce rapport : chiffres uniquement.


## 0. Définitions et vérification des couvertures

| approach | unit | denominator_units | coverage | usable_if |
|---|---|---|---|---|
| ring | cercle (PI ou PE) x semaine ISO | 2 cercles x semaines | heures où >= 80% des tronçons sélectionnés du cercle sont observés / heures locales attendues | temporal_coverage >= 0.9 |
| segment | tronçon x semaine ISO | tronçons sélectionnés x semaines | heures observées du tronçon / heures locales attendues | temporal_coverage >= 0.9 |
| both | année |  | année = année civile du lundi (week_start) dans usable_week_share_by_year.csv ; l'année ISO est publiée ici en parallèle | semaines tronquées par le bord de la grille comptées comme non utilisables |

| year | n_units_weeks | p1_usable_share | usable_after_current_reconstruction_share | alt_cell_coverage_ge_threshold_share | approach |
|---|---|---|---|---|---|
| 2019 | 2 | 0.000 | 0.000 | 0.000 | ring |
| 2020 | 104 | 0.942 | 0.952 | 1.000 | ring |
| 2021 | 104 | 0.875 | 0.942 | 0.971 | ring |
| 2022 | 104 | 0.692 | 0.865 | 0.837 | ring |
| 2023 | 104 | 0.510 | 0.769 | 0.808 | ring |
| 2024 | 106 | 0.708 | 0.830 | 0.849 | ring |
| 2025 | 104 | 0.875 | 0.904 | 0.856 | ring |
| 2019 | 142 | 0.000 | 0.000 |  | segment |
| 2020 | 7384 | 0.953 | 0.965 |  | segment |
| 2021 | 7384 | 0.924 | 0.953 |  | segment |
| 2022 | 7384 | 0.758 | 0.857 |  | segment |
| 2023 | 7384 | 0.763 | 0.893 |  | segment |
| 2024 | 7526 | 0.799 | 0.863 |  | segment |
| 2025 | 7384 | 0.855 | 0.881 |  | segment |

Comparaison avec `weekly/units_weekly.parquet` du pipeline :

| rows_recomputed | rows_stored | rows_only_one_side | is_usable_disagreements | max_abs_coverage_difference |
|---|---|---|---|---|
| 45216 | 45216 | 0 | 0 | 0.000 |


## 1. Interruptions réelles

| year | direction | isolee_1h | courte_2_6h | intra_jour_7_23h | jour_24_47h | multi_jours_48_167h | semaine_ou_plus_168h |
|---|---|---|---|---|---|---|---|
| 2020 | PE | 3756 | 655 | 987 | 21 | 10 | 7 |
| 2020 | PI | 3776 | 665 | 1095 | 20 | 9 | 7 |
| 2021 | PE | 4684 | 988 | 1293 | 14 | 26 | 9 |
| 2021 | PI | 4641 | 1034 | 1392 | 14 | 25 | 9 |
| 2022 | PE | 5643 | 2239 | 1445 | 119 | 32 | 80 |
| 2022 | PI | 5464 | 2215 | 1627 | 120 | 32 | 81 |
| 2023 | PE | 10052 | 3463 | 1851 | 14 | 26 | 10 |
| 2023 | PI | 9980 | 3466 | 2079 | 14 | 26 | 10 |
| 2024 | PE | 6962 | 2533 | 1572 | 293 | 227 | 12 |
| 2024 | PI | 7062 | 2539 | 1792 | 291 | 228 | 11 |
| 2025 | PE | 3431 | 807 | 1300 | 26 | 91 | 9 |
| 2025 | PI | 3399 | 832 | 1300 | 24 | 91 | 9 |

Motif principal des semaines-cercles non utilisables (P1), par année :

| start_year | direction | deficit_cellulaire | panne_generale_du_cercle | pannes_partielles_simultanees_(couverture_cellulaire_ok) | semaine_tronquee_bord_grille | utilisable |
|---|---|---|---|---|---|---|
| 2019 | PE | 0 | 0 | 0 | 1 | 0 |
| 2019 | PI | 0 | 0 | 0 | 1 | 0 |
| 2020 | PE | 0 | 0 | 4 | 0 | 48 |
| 2020 | PI | 0 | 0 | 2 | 0 | 50 |
| 2021 | PE | 1 | 0 | 6 | 0 | 45 |
| 2021 | PI | 0 | 0 | 6 | 0 | 46 |
| 2022 | PE | 0 | 7 | 8 | 0 | 37 |
| 2022 | PI | 1 | 7 | 9 | 0 | 35 |
| 2023 | PE | 6 | 2 | 16 | 0 | 28 |
| 2023 | PI | 9 | 2 | 16 | 0 | 25 |
| 2024 | PE | 3 | 5 | 6 | 0 | 39 |
| 2024 | PI | 3 | 5 | 9 | 0 | 36 |
| 2025 | PE | 2 | 2 | 2 | 1 | 45 |
| 2025 | PI | 1 | 2 | 2 | 1 | 46 |

Indicateurs par année (dont 2023) :

| start_year | direction | n_ring_weeks | p1_usable_share | mean_cell_coverage | mean_temporal_coverage | mean_hours_missing_ge20pct | mean_hours_missing_ge90pct | mean_share_segments_week_ok | share_cell_cov_ok_but_temporal_ko |
|---|---|---|---|---|---|---|---|---|---|
| 2019 | PE | 1 | 0.000 | 0.704 | 0.714 | 0.000 | 0.000 | 0.000 | 0.000 |
| 2019 | PI | 1 | 0.000 | 0.704 | 0.714 | 0.000 | 0.000 | 0.000 | 0.000 |
| 2020 | PE | 52 | 0.923 | 0.965 | 0.959 | 6.923 | 1.058 | 0.959 | 0.077 |
| 2020 | PI | 52 | 0.962 | 0.964 | 0.959 | 6.942 | 1.058 | 0.948 | 0.038 |
| 2021 | PE | 52 | 0.865 | 0.956 | 0.948 | 8.654 | 1.115 | 0.923 | 0.115 |
| 2021 | PI | 52 | 0.885 | 0.955 | 0.945 | 9.173 | 1.115 | 0.926 | 0.115 |
| 2022 | PE | 52 | 0.712 | 0.905 | 0.890 | 18.442 | 9.365 | 0.766 | 0.154 |
| 2022 | PI | 52 | 0.673 | 0.903 | 0.885 | 19.269 | 9.365 | 0.750 | 0.173 |
| 2023 | PE | 52 | 0.538 | 0.924 | 0.906 | 15.808 | 4.538 | 0.774 | 0.308 |
| 2023 | PI | 52 | 0.481 | 0.921 | 0.898 | 17.154 | 4.538 | 0.751 | 0.308 |
| 2024 | PE | 53 | 0.736 | 0.887 | 0.880 | 20.075 | 12.377 | 0.806 | 0.113 |
| 2024 | PI | 53 | 0.679 | 0.885 | 0.875 | 21.000 | 12.377 | 0.793 | 0.170 |
| 2025 | PE | 52 | 0.865 | 0.911 | 0.928 | 10.288 | 3.212 | 0.848 | 0.038 |
| 2025 | PI | 52 | 0.885 | 0.912 | 0.925 | 10.827 | 3.212 | 0.863 | 0.038 |


## 2. Campagne de masquage

Mêmes masques pour toutes les méthodes ; vérité = moyenne avant masquage sur les cellules observées ; cellules non reconstruites traitées comme en M0 (aucune exclusion de cas). Voir `02_masquages/`.


## 3. Variantes retenues au criblage (2020-2023 uniquement)

| parametre | valeur |
|---|---|
| partial_day_method | M2_d2_residcorr |
| behaviour_top | ['M6_mae_k10_weighted', 'M6_combo_k5_weighted'] |
| hybrid_base | M6_mae_k10_weighted |
| hybrid_spatial_method | M2_d2_residcorr |
| selection_rule | MAE hebdomadaire, tronçons, 2020-2023, cadre historique (jamais 2024-2025) |


### 4. Erreur hebdomadaire — segment, dev, cadre historical (tous scénarios, 15 meilleures MAE)

| method | n | mae | rmse | bias | median_ae | p90_ae | p95_ae | mean_success_rate | failure_rate | mae_gain_vs_m0 |
|---|---|---|---|---|---|---|---|---|---|---|
| M3_profil_cal_adj_semaine | 8274.000 | 0.190 | 0.360 | 0.002 | 0.123 | 0.428 | 0.567 | 1.000 | 0.000 | 0.445 |
| M7_cal_adj_spatial | 8274.000 | 0.206 | 0.316 | 0.024 | 0.123 | 0.491 | 0.672 | 0.862 | 0.000 | 0.400 |
| M7_cal_adj | 8253.000 | 0.210 | 0.323 | 0.034 | 0.124 | 0.502 | 0.677 | 0.852 | 0.003 | 0.389 |
| M7_cal_adj_win52 | 8253.000 | 0.214 | 0.330 | 0.035 | 0.125 | 0.528 | 0.706 | 0.836 | 0.003 | 0.377 |
| D_calcoef | 8253.000 | 0.214 | 0.318 | 0.029 | 0.136 | 0.502 | 0.676 | 0.860 | 0.003 | 0.376 |
| M7_cal | 8253.000 | 0.234 | 0.349 | 0.063 | 0.152 | 0.542 | 0.732 | 0.852 | 0.003 | 0.317 |
| M6_mae_k10_weighted | 8253.000 | 0.250 | 0.386 | 0.066 | 0.145 | 0.610 | 0.844 | 0.852 | 0.003 | 0.273 |
| M6_combo_k5_weighted | 8253.000 | 0.255 | 0.392 | 0.066 | 0.153 | 0.621 | 0.857 | 0.852 | 0.003 | 0.258 |
| M2_d5_invdist | 8274.000 | 0.305 | 0.430 | 0.037 | 0.208 | 0.725 | 0.910 | 0.176 | 0.000 | 0.110 |
| M2_d5_residcorr | 8274.000 | 0.306 | 0.430 | 0.037 | 0.209 | 0.725 | 0.910 | 0.176 | 0.000 | 0.108 |
| M2_d5_rawcorr | 8274.000 | 0.307 | 0.432 | 0.038 | 0.210 | 0.726 | 0.910 | 0.176 | 0.000 | 0.106 |
| M2_d5_uniform | 8274.000 | 0.308 | 0.433 | 0.038 | 0.210 | 0.725 | 0.910 | 0.176 | 0.000 | 0.104 |
| M2_d4_invdist | 8274.000 | 0.308 | 0.433 | 0.041 | 0.209 | 0.729 | 0.914 | 0.164 | 0.000 | 0.102 |
| M2_d4_residcorr | 8274.000 | 0.309 | 0.433 | 0.042 | 0.210 | 0.729 | 0.914 | 0.164 | 0.000 | 0.101 |
| M2_d4_rawcorr | 8274.000 | 0.309 | 0.434 | 0.042 | 0.210 | 0.730 | 0.914 | 0.164 | 0.000 | 0.099 |

_36 lignes au total : voir le CSV._


### 4. Erreur hebdomadaire — segment, oos, cadre historical (tous scénarios, 15 meilleures MAE)

| method | n | mae | rmse | bias | median_ae | p90_ae | p95_ae | mean_success_rate | failure_rate | mae_gain_vs_m0 |
|---|---|---|---|---|---|---|---|---|---|---|
| M3_profil_cal_adj_semaine | 6090.000 | 0.219 | 0.351 | -0.011 | 0.144 | 0.487 | 0.681 | 1.000 | 0.000 | 0.210 |
| M7_cal_adj_spatial | 6075.000 | 0.221 | 0.356 | 0.039 | 0.139 | 0.517 | 0.710 | 0.844 | 0.002 | 0.204 |
| M7_cal_adj | 6053.000 | 0.225 | 0.392 | 0.039 | 0.141 | 0.524 | 0.717 | 0.838 | 0.006 | 0.191 |
| M7_cal_adj_win52 | 6053.000 | 0.226 | 0.396 | 0.043 | 0.138 | 0.526 | 0.725 | 0.836 | 0.006 | 0.185 |
| M7_cal | 6053.000 | 0.233 | 0.401 | 0.032 | 0.147 | 0.545 | 0.735 | 0.838 | 0.006 | 0.159 |
| M6_mae_k10_weighted | 6053.000 | 0.234 | 0.405 | 0.039 | 0.144 | 0.553 | 0.750 | 0.866 | 0.006 | 0.159 |
| M6_combo_k5_weighted | 6053.000 | 0.240 | 0.411 | 0.047 | 0.149 | 0.564 | 0.762 | 0.866 | 0.006 | 0.136 |
| D_calcoef | 6053.000 | 0.253 | 0.444 | 0.026 | 0.173 | 0.551 | 0.730 | 0.876 | 0.006 | 0.087 |
| M2_d2_invdist | 6075.000 | 0.254 | 0.395 | 0.024 | 0.159 | 0.599 | 0.806 | 0.121 | 0.002 | 0.083 |
| M2_d2_residcorr | 6075.000 | 0.254 | 0.395 | 0.024 | 0.159 | 0.601 | 0.806 | 0.121 | 0.002 | 0.083 |
| M2_d2_rawcorr | 6075.000 | 0.255 | 0.396 | 0.024 | 0.159 | 0.601 | 0.809 | 0.121 | 0.002 | 0.082 |
| M2_d5_invdist | 6090.000 | 0.255 | 0.407 | 0.012 | 0.157 | 0.599 | 0.804 | 0.156 | 0.000 | 0.082 |
| M2_d2_uniform | 6075.000 | 0.255 | 0.396 | 0.024 | 0.160 | 0.600 | 0.807 | 0.121 | 0.002 | 0.081 |
| M2_d4_invdist | 6090.000 | 0.256 | 0.403 | 0.016 | 0.158 | 0.601 | 0.809 | 0.148 | 0.000 | 0.078 |
| M2_topcorr5 | 6090.000 | 0.256 | 0.407 | 0.016 | 0.158 | 0.601 | 0.805 | 0.135 | 0.000 | 0.077 |

_36 lignes au total : voir le CSV._


### 4. Erreur hebdomadaire — segment, oos, cadre realtime (tous scénarios, 15 meilleures MAE)

| method | n | mae | rmse | bias | median_ae | p90_ae | p95_ae | mean_success_rate | failure_rate | mae_gain_vs_m0 |
|---|---|---|---|---|---|---|---|---|---|---|
| M3_profil_cal_adj_semaine | 6090.000 | 0.219 | 0.351 | -0.011 | 0.144 | 0.487 | 0.681 | 1.000 | 0.000 | 0.210 |
| M7_cal_adj_spatial | 6075.000 | 0.224 | 0.359 | 0.037 | 0.142 | 0.519 | 0.707 | 0.844 | 0.002 | 0.191 |
| M7_cal_adj | 6053.000 | 0.228 | 0.395 | 0.038 | 0.144 | 0.529 | 0.717 | 0.838 | 0.006 | 0.177 |
| M7_cal_adj_win52 | 6053.000 | 0.230 | 0.400 | 0.045 | 0.139 | 0.535 | 0.739 | 0.835 | 0.006 | 0.171 |
| M7_cal | 6053.000 | 0.241 | 0.407 | 0.026 | 0.157 | 0.549 | 0.741 | 0.838 | 0.006 | 0.131 |
| M6_mae_k10_weighted | 6053.000 | 0.243 | 0.412 | 0.035 | 0.155 | 0.568 | 0.762 | 0.866 | 0.006 | 0.126 |
| M6_combo_k5_weighted | 6053.000 | 0.248 | 0.418 | 0.046 | 0.158 | 0.583 | 0.779 | 0.866 | 0.006 | 0.107 |
| D_calcoef | 6053.000 | 0.253 | 0.444 | 0.026 | 0.173 | 0.551 | 0.730 | 0.876 | 0.006 | 0.087 |
| M2_d2_invdist | 6075.000 | 0.254 | 0.395 | 0.024 | 0.159 | 0.599 | 0.806 | 0.121 | 0.002 | 0.083 |
| M2_d2_residcorr | 6075.000 | 0.254 | 0.395 | 0.024 | 0.159 | 0.601 | 0.806 | 0.121 | 0.002 | 0.083 |
| M2_d2_rawcorr | 6075.000 | 0.255 | 0.396 | 0.024 | 0.159 | 0.601 | 0.809 | 0.121 | 0.002 | 0.082 |
| M2_d5_invdist | 6090.000 | 0.255 | 0.407 | 0.012 | 0.157 | 0.599 | 0.804 | 0.156 | 0.000 | 0.082 |
| M2_d2_uniform | 6075.000 | 0.255 | 0.396 | 0.024 | 0.160 | 0.600 | 0.807 | 0.121 | 0.002 | 0.081 |
| M2_d4_invdist | 6090.000 | 0.256 | 0.403 | 0.016 | 0.158 | 0.601 | 0.809 | 0.148 | 0.000 | 0.078 |
| M2_topcorr5 | 6090.000 | 0.256 | 0.407 | 0.016 | 0.158 | 0.601 | 0.805 | 0.135 | 0.000 | 0.077 |

_36 lignes au total : voir le CSV._


### 4. Erreur hebdomadaire — ring, dev, cadre historical (tous scénarios, 15 meilleures MAE)

| method | n | mae | rmse | bias | median_ae | p90_ae | p95_ae | mean_success_rate | failure_rate | mae_gain_vs_m0 |
|---|---|---|---|---|---|---|---|---|---|---|
| M3_profil_cal_adj_semaine | 548.000 | 0.036 | 0.077 | -0.004 | 0.004 | 0.135 | 0.200 | 1.000 | 0.000 | 0.608 |
| M7_cal_adj | 548.000 | 0.039 | 0.087 | -0.002 | 0.004 | 0.139 | 0.217 | 0.939 | 0.000 | 0.575 |
| M7_cal_adj_spatial | 548.000 | 0.039 | 0.092 | -0.003 | 0.002 | 0.151 | 0.220 | 0.960 | 0.000 | 0.568 |
| M7_cal_adj_win52 | 548.000 | 0.040 | 0.094 | -0.002 | 0.003 | 0.140 | 0.218 | 0.935 | 0.000 | 0.560 |
| D_calcoef | 548.000 | 0.042 | 0.086 | -0.005 | 0.004 | 0.153 | 0.219 | 0.955 | 0.000 | 0.538 |
| M7_cal | 548.000 | 0.045 | 0.102 | 0.005 | 0.004 | 0.157 | 0.237 | 0.939 | 0.000 | 0.509 |
| M6_combo_k5_weighted | 548.000 | 0.048 | 0.125 | 0.005 | 0.004 | 0.155 | 0.228 | 0.939 | 0.000 | 0.477 |
| M6_mae_k10_weighted | 548.000 | 0.048 | 0.127 | 0.004 | 0.004 | 0.160 | 0.232 | 0.939 | 0.000 | 0.469 |
| M4_chrono_w4 | 548.000 | 0.076 | 0.166 | 0.001 | 0.006 | 0.249 | 0.357 | 0.966 | 0.000 | 0.168 |
| M1_profil_interp | 548.000 | 0.076 | 0.191 | 0.000 | 0.007 | 0.257 | 0.460 | 1.000 | 0.000 | 0.164 |
| M2_d5_invdist | 548.000 | 0.081 | 0.175 | 0.005 | 0.003 | 0.300 | 0.427 | 0.725 | 0.000 | 0.107 |
| M2_d5_residcorr | 548.000 | 0.081 | 0.175 | 0.005 | 0.003 | 0.300 | 0.428 | 0.725 | 0.000 | 0.105 |
| M2_d5_rawcorr | 548.000 | 0.081 | 0.175 | 0.005 | 0.003 | 0.300 | 0.428 | 0.725 | 0.000 | 0.103 |
| M2_d5_uniform | 548.000 | 0.082 | 0.175 | 0.005 | 0.003 | 0.300 | 0.429 | 0.725 | 0.000 | 0.101 |
| M2_d4_invdist | 548.000 | 0.082 | 0.176 | 0.006 | 0.002 | 0.304 | 0.435 | 0.719 | 0.000 | 0.094 |

_36 lignes au total : voir le CSV._


### 4. Erreur hebdomadaire — ring, oos, cadre historical (tous scénarios, 15 meilleures MAE)

| method | n | mae | rmse | bias | median_ae | p90_ae | p95_ae | mean_success_rate | failure_rate | mae_gain_vs_m0 |
|---|---|---|---|---|---|---|---|---|---|---|
| M7_cal_adj_spatial | 278.000 | 0.056 | 0.121 | 0.011 | 0.004 | 0.162 | 0.238 | 0.942 | 0.000 | 0.408 |
| M3_profil_cal_adj_semaine | 278.000 | 0.056 | 0.123 | -0.002 | 0.006 | 0.186 | 0.254 | 1.000 | 0.000 | 0.404 |
| M7_cal_adj | 278.000 | 0.062 | 0.131 | 0.018 | 0.006 | 0.170 | 0.284 | 0.908 | 0.000 | 0.347 |
| M7_cal_adj_win52 | 278.000 | 0.063 | 0.133 | 0.018 | 0.007 | 0.178 | 0.287 | 0.898 | 0.000 | 0.336 |
| M6_combo_k5_weighted | 278.000 | 0.064 | 0.139 | 0.020 | 0.007 | 0.167 | 0.294 | 0.920 | 0.000 | 0.322 |
| M5_cal_k5 | 278.000 | 0.066 | 0.127 | -0.011 | 0.009 | 0.220 | 0.320 | 0.971 | 0.000 | 0.308 |
| M6_mae_k10_weighted | 278.000 | 0.066 | 0.139 | 0.016 | 0.006 | 0.183 | 0.286 | 0.920 | 0.000 | 0.306 |
| M7_cal | 278.000 | 0.066 | 0.136 | 0.014 | 0.007 | 0.183 | 0.288 | 0.908 | 0.000 | 0.302 |
| D_calcoef | 278.000 | 0.077 | 0.151 | 0.015 | 0.007 | 0.266 | 0.363 | 0.936 | 0.000 | 0.187 |
| M3_profil_cal_adj_jour | 278.000 | 0.077 | 0.159 | -0.023 | 0.009 | 0.256 | 0.407 | 1.000 | 0.000 | 0.184 |
| M3_profil_cal | 278.000 | 0.080 | 0.160 | -0.024 | 0.011 | 0.256 | 0.411 | 1.000 | 0.000 | 0.157 |
| M2_d5_residcorr | 278.000 | 0.080 | 0.165 | -0.007 | 0.006 | 0.296 | 0.407 | 0.647 | 0.000 | 0.155 |
| M2_d5_invdist | 278.000 | 0.080 | 0.164 | -0.007 | 0.005 | 0.296 | 0.407 | 0.647 | 0.000 | 0.155 |
| M2_d5_rawcorr | 278.000 | 0.080 | 0.165 | -0.007 | 0.006 | 0.296 | 0.407 | 0.647 | 0.000 | 0.154 |
| M2_d5_uniform | 278.000 | 0.080 | 0.165 | -0.006 | 0.006 | 0.296 | 0.407 | 0.647 | 0.000 | 0.153 |

_36 lignes au total : voir le CSV._


### 4. Erreur hebdomadaire — ring, oos, cadre realtime (tous scénarios, 15 meilleures MAE)

| method | n | mae | rmse | bias | median_ae | p90_ae | p95_ae | mean_success_rate | failure_rate | mae_gain_vs_m0 |
|---|---|---|---|---|---|---|---|---|---|---|
| M3_profil_cal_adj_semaine | 278.000 | 0.056 | 0.123 | -0.002 | 0.006 | 0.186 | 0.254 | 1.000 | 0.000 | 0.404 |
| M7_cal_adj_spatial | 278.000 | 0.058 | 0.124 | 0.010 | 0.004 | 0.175 | 0.252 | 0.942 | 0.000 | 0.385 |
| M7_cal_adj | 278.000 | 0.064 | 0.133 | 0.017 | 0.006 | 0.182 | 0.284 | 0.906 | 0.000 | 0.322 |
| M7_cal_adj_win52 | 278.000 | 0.065 | 0.134 | 0.019 | 0.007 | 0.186 | 0.297 | 0.895 | 0.000 | 0.320 |
| M6_combo_k5_weighted | 278.000 | 0.068 | 0.142 | 0.019 | 0.007 | 0.188 | 0.294 | 0.920 | 0.000 | 0.279 |
| M7_cal | 278.000 | 0.070 | 0.140 | 0.012 | 0.007 | 0.202 | 0.293 | 0.906 | 0.000 | 0.260 |
| M6_mae_k10_weighted | 278.000 | 0.070 | 0.143 | 0.014 | 0.007 | 0.198 | 0.288 | 0.920 | 0.000 | 0.257 |
| M5_cal_k5 | 278.000 | 0.071 | 0.135 | -0.017 | 0.012 | 0.235 | 0.334 | 0.971 | 0.000 | 0.253 |
| D_calcoef | 278.000 | 0.077 | 0.151 | 0.015 | 0.007 | 0.266 | 0.363 | 0.936 | 0.000 | 0.187 |
| M3_profil_cal_adj_jour | 278.000 | 0.077 | 0.159 | -0.023 | 0.009 | 0.256 | 0.407 | 1.000 | 0.000 | 0.184 |
| M3_profil_cal | 278.000 | 0.080 | 0.160 | -0.024 | 0.011 | 0.256 | 0.411 | 1.000 | 0.000 | 0.157 |
| M2_d5_residcorr | 278.000 | 0.080 | 0.165 | -0.007 | 0.006 | 0.296 | 0.407 | 0.647 | 0.000 | 0.155 |
| M2_d5_invdist | 278.000 | 0.080 | 0.164 | -0.007 | 0.005 | 0.296 | 0.407 | 0.647 | 0.000 | 0.155 |
| M2_d5_rawcorr | 278.000 | 0.080 | 0.165 | -0.007 | 0.006 | 0.296 | 0.407 | 0.647 | 0.000 | 0.154 |
| M2_d5_uniform | 278.000 | 0.080 | 0.165 | -0.006 | 0.006 | 0.296 | 0.407 | 0.647 | 0.000 | 0.153 |

_36 lignes au total : voir le CSV._


## 5. Meilleure méthode par scénario (tronçons, cadre historique)

| period | scenario | method | n | mae | p90_ae | mean_success_rate | mae_gain_vs_m0 |
|---|---|---|---|---|---|---|---|
| dev | dispersee_15h | M2_d4_residcorr | 36.000 | 0.073 | 0.166 | 1.000 | 0.733 |
| dev | dispersee_30h | M2_d2_invdist | 36.000 | 0.119 | 0.308 | 1.000 | 0.699 |
| dev | isolee_1h | M2_d1_rawcorr | 36.000 | 0.008 | 0.020 | 0.972 | 0.833 |
| dev | isolee_24h | M2_d1_residcorr | 36.000 | 0.126 | 0.279 | 1.000 | 0.651 |
| dev | isolee_3h | D_calcoef | 36.000 | 0.036 | 0.061 | 1.000 | 0.743 |
| dev | isolee_6h | D_calcoef | 36.000 | 0.040 | 0.095 | 1.000 | 0.819 |
| dev | jour_1 | M2_d2_residcorr | 36.000 | 0.097 | 0.189 | 1.000 | 0.744 |
| dev | jours_2_consecutifs | M2_topcorr5 | 36.000 | 0.174 | 0.338 | 1.000 | 0.672 |
| dev | jours_2_non_consecutifs | M2_d2_rawcorr | 36.000 | 0.173 | 0.378 | 1.000 | 0.566 |
| dev | jours_3_consecutifs | M2_d2_invdist | 36.000 | 0.265 | 0.662 | 1.000 | 0.636 |
| dev | par_jour_3a4h | M2_d2_invdist | 36.000 | 0.086 | 0.215 | 1.000 | 0.722 |
| dev | realiste_cercle | M3_profil_cal_adj_semaine | 1554.000 | 0.132 | 0.221 | 1.000 | 0.651 |
| dev | realiste_troncon | M2_d4_invdist | 36.000 | 0.053 | 0.106 | 1.000 | 0.893 |
| dev | spatiale_both_rings_24h | M7_cal_adj | 3443.000 | 0.176 | 0.395 | 1.000 | 0.500 |
| dev | spatiale_distant_24h | M2_d2_residcorr | 94.000 | 0.095 | 0.196 | 1.000 | 0.699 |
| dev | spatiale_neighbours_24h | M7_cal_adj_spatial | 128.000 | 0.128 | 0.267 | 1.000 | 0.589 |
| dev | spatiale_ring_full_24h | M7_cal_adj_win52 | 1697.000 | 0.186 | 0.465 | 1.000 | 0.356 |
| dev | spatiale_ring_major_24h | M7_cal_adj_spatial | 890.000 | 0.191 | 0.409 | 1.000 | 0.456 |
| dev | spatiale_single_24h | M2_topcorr5 | 36.000 | 0.071 | 0.176 | 1.000 | 0.815 |
| oos | dispersee_15h | M1_profil_interp | 24.000 | 0.063 | 0.151 | 1.000 | 0.805 |
| oos | dispersee_30h | M3_profil_cal_adj_semaine | 24.000 | 0.129 | 0.288 | 1.000 | 0.538 |
| oos | isolee_1h | M2_d1_residcorr | 24.000 | 0.010 | 0.023 | 0.958 | 0.745 |
| oos | isolee_24h | M2_topcorr5 | 24.000 | 0.096 | 0.211 | 1.000 | 0.696 |
| oos | isolee_3h | M2_d2_uniform | 24.000 | 0.024 | 0.051 | 1.000 | 0.766 |
| oos | isolee_6h | M2_d1_residcorr | 24.000 | 0.048 | 0.130 | 0.958 | 0.770 |
| oos | jour_1 | M7_cal_adj_spatial | 24.000 | 0.124 | 0.215 | 1.000 | 0.397 |
| oos | jours_2_consecutifs | M2_d2_residcorr | 24.000 | 0.181 | 0.345 | 1.000 | 0.738 |
| oos | jours_2_non_consecutifs | M7_cal_adj_spatial | 24.000 | 0.150 | 0.362 | 1.000 | 0.587 |
| oos | jours_3_consecutifs | M2_d1_invdist | 24.000 | 0.326 | 0.580 | 0.999 | 0.640 |
| oos | par_jour_3a4h | M1_profil_interp | 24.000 | 0.111 | 0.293 | 1.000 | 0.635 |
| oos | realiste_cercle | M3_profil_cal_adj_semaine | 1021.000 | 0.174 | 0.322 | 1.000 | 0.471 |
| oos | realiste_troncon | M2_d2_uniform | 24.000 | 0.058 | 0.098 | 1.000 | 0.902 |
| oos | spatiale_both_rings_24h | M7_cal_adj_win52 | 2672.000 | 0.240 | 0.539 | 0.948 | 0.101 |
| oos | spatiale_distant_24h | M2_d2_invdist | 64.000 | 0.134 | 0.331 | 0.999 | 0.612 |
| oos | spatiale_neighbours_24h | M7_cal_adj_spatial | 81.000 | 0.140 | 0.286 | 1.000 | 0.591 |
| oos | spatiale_ring_full_24h | M6_mae_k10_weighted | 1306.000 | 0.158 | 0.354 | 1.000 | 0.371 |
| oos | spatiale_ring_major_24h | M7_cal_adj_win52 | 634.000 | 0.220 | 0.526 | 0.950 | 0.100 |
| oos | spatiale_single_24h | M2_d2_invdist | 24.000 | 0.099 | 0.251 | 1.000 | 0.626 |


## 6. Journées manquantes : reconstruction horaire puis moyenne (approche 1) ou moyenne directe (approche 2)

| approach | method | n | mae | rmse | bias | p90_ae |
|---|---|---|---|---|---|---|
| daily_direct | M7_cal_adj_win52 | 6530.000 | 1.263 | 1.823 | -0.141 | 2.966 |
| daily_direct | M7_cal_adj | 6659.000 | 1.279 | 1.829 | -0.066 | 2.933 |
| daily_direct | M7_cal_adj_spatial | 6965.000 | 1.280 | 1.850 | -0.105 | 2.978 |
| hourly_then_mean | M2_d2_invdist | 1009.000 | 1.323 | 2.102 | -0.202 | 3.465 |
| hourly_then_mean | M2_d2_residcorr | 1009.000 | 1.327 | 2.103 | -0.196 | 3.481 |
| hourly_then_mean | M2_topcorr5 | 1065.000 | 1.330 | 2.037 | -0.188 | 3.350 |
| hourly_then_mean | M2_d2_rawcorr | 1009.000 | 1.336 | 2.110 | -0.194 | 3.518 |
| hourly_then_mean | M2_d2_uniform | 1009.000 | 1.344 | 2.115 | -0.190 | 3.526 |
| hourly_then_mean | M2_d4_invdist | 1100.000 | 1.352 | 2.071 | -0.226 | 3.366 |
| daily_direct | D_calcoef | 6809.000 | 1.358 | 1.898 | -0.072 | 3.054 |
| hourly_then_mean | M2_d4_residcorr | 1100.000 | 1.371 | 2.073 | -0.214 | 3.476 |
| hourly_then_mean | M2_d4_rawcorr | 1100.000 | 1.398 | 2.105 | -0.211 | 3.515 |
| hourly_then_mean | M2_d5_invdist | 1146.000 | 1.402 | 2.122 | -0.258 | 3.453 |
| hourly_then_mean | M2_d4_uniform | 1100.000 | 1.421 | 2.134 | -0.203 | 3.519 |
| hourly_then_mean | M2_d5_residcorr | 1146.000 | 1.428 | 2.129 | -0.240 | 3.544 |
| hourly_then_mean | M2_d1_residcorr | 836.000 | 1.447 | 2.477 | -0.262 | 4.024 |
| hourly_then_mean | M2_d1_rawcorr | 836.000 | 1.450 | 2.479 | -0.262 | 4.027 |
| hourly_then_mean | M2_d1_invdist | 836.000 | 1.452 | 2.480 | -0.262 | 4.027 |
| hourly_then_mean | M2_d1_uniform | 836.000 | 1.452 | 2.480 | -0.262 | 4.027 |
| hourly_then_mean | M2_d5_rawcorr | 1146.000 | 1.466 | 2.174 | -0.234 | 3.646 |
| hourly_then_mean | M3_profil_cal_adj_semaine | 6966.000 | 1.479 | 2.087 | -0.001 | 3.228 |
| hourly_then_mean | M2_d5_uniform | 1146.000 | 1.492 | 2.212 | -0.221 | 3.693 |
| daily_direct | M7_cal | 6659.000 | 1.494 | 2.090 | 0.184 | 3.352 |
| daily_direct | M6_mae_k10_weighted | 6660.000 | 1.625 | 2.451 | 0.204 | 3.812 |
| daily_direct | M6_combo_k5_weighted | 6660.000 | 1.670 | 2.501 | 0.210 | 3.889 |

_34 lignes au total : voir le CSV._


## 7. Fiabilité (méthode de politique : M3_profil_cal_adj_semaine)

| period | framework | indicator | spearman_vs_abs_error | n | method |
|---|---|---|---|---|---|
| dev | historical | coverage | -0.294 | 8274 | M3_profil_cal_adj_semaine |
| dev | historical | n_missing_h | 0.296 | 8274 | M3_profil_cal_adj_semaine |
| dev | historical | n_gaps | -0.114 | 8274 | M3_profil_cal_adj_semaine |
| dev | historical | max_gap_h | 0.373 | 8274 | M3_profil_cal_adj_semaine |
| dev | historical | n_full_missing_days | 0.362 | 8274 | M3_profil_cal_adj_semaine |
| dev | historical | spatial_availability | -0.099 | 8274 | M3_profil_cal_adj_semaine |
| dev | historical | ring_simultaneous_share | 0.110 | 8274 | M3_profil_cal_adj_semaine |
| dev | historical | knn_best_distance |  | 0 | M3_profil_cal_adj_semaine |
| dev | historical | knn_dispersion |  | 0 | M3_profil_cal_adj_semaine |
| dev | historical | predicted_abs_error | 0.349 | 8274 | M3_profil_cal_adj_semaine |
| dev | historical | ridge_predicted_abs_error | 0.307 | 8274 | M3_profil_cal_adj_semaine |
| oos | historical | coverage | -0.386 | 6090 | M3_profil_cal_adj_semaine |
| oos | historical | n_missing_h | 0.386 | 6090 | M3_profil_cal_adj_semaine |
| oos | historical | n_gaps | -0.086 | 6090 | M3_profil_cal_adj_semaine |
| oos | historical | max_gap_h | 0.471 | 6090 | M3_profil_cal_adj_semaine |
| oos | historical | n_full_missing_days | 0.461 | 6090 | M3_profil_cal_adj_semaine |
| oos | historical | spatial_availability | -0.071 | 6090 | M3_profil_cal_adj_semaine |
| oos | historical | ring_simultaneous_share | 0.101 | 6090 | M3_profil_cal_adj_semaine |
| oos | historical | knn_best_distance |  | 0 | M3_profil_cal_adj_semaine |
| oos | historical | knn_dispersion |  | 0 | M3_profil_cal_adj_semaine |
| oos | historical | predicted_abs_error | 0.430 | 6090 | M3_profil_cal_adj_semaine |
| oos | historical | ridge_predicted_abs_error | 0.381 | 6090 | M3_profil_cal_adj_semaine |
| oos | realtime | coverage | -0.386 | 6090 | M3_profil_cal_adj_semaine |
| oos | realtime | n_missing_h | 0.386 | 6090 | M3_profil_cal_adj_semaine |
| oos | realtime | n_gaps | -0.086 | 6090 | M3_profil_cal_adj_semaine |
| oos | realtime | max_gap_h | 0.471 | 6090 | M3_profil_cal_adj_semaine |
| oos | realtime | n_full_missing_days | 0.461 | 6090 | M3_profil_cal_adj_semaine |
| oos | realtime | spatial_availability | -0.071 | 6090 | M3_profil_cal_adj_semaine |
| oos | realtime | ring_simultaneous_share | 0.101 | 6090 | M3_profil_cal_adj_semaine |
| oos | realtime | knn_best_distance |  | 0 | M3_profil_cal_adj_semaine |
| oos | realtime | knn_dispersion |  | 0 | M3_profil_cal_adj_semaine |
| oos | realtime | predicted_abs_error | 0.430 | 6090 | M3_profil_cal_adj_semaine |
| oos | realtime | ridge_predicted_abs_error | 0.381 | 6090 | M3_profil_cal_adj_semaine |

| period | framework | decile | n | mean_predicted | mae | p90_ae | share_below_prediction | method |
|---|---|---|---|---|---|---|---|---|
| dev | historical | 0 | 828 | 0.133 | 0.056 | 0.145 | 0.891 | M3_profil_cal_adj_semaine |
| dev | historical | 1 | 827 | 0.221 | 0.099 | 0.228 | 0.903 | M3_profil_cal_adj_semaine |
| dev | historical | 2 | 827 | 0.438 | 0.193 | 0.433 | 0.900 | M3_profil_cal_adj_semaine |
| dev | historical | 3 | 828 | 0.448 | 0.242 | 0.562 | 0.830 | M3_profil_cal_adj_semaine |
| dev | historical | 4 | 827 | 0.448 | 0.215 | 0.501 | 0.874 | M3_profil_cal_adj_semaine |
| dev | historical | 5 | 827 | 0.448 | 0.186 | 0.388 | 0.931 | M3_profil_cal_adj_semaine |
| dev | historical | 6 | 828 | 0.448 | 0.180 | 0.372 | 0.946 | M3_profil_cal_adj_semaine |
| dev | historical | 7 | 827 | 0.448 | 0.195 | 0.439 | 0.902 | M3_profil_cal_adj_semaine |
| dev | historical | 8 | 827 | 0.448 | 0.200 | 0.416 | 0.926 | M3_profil_cal_adj_semaine |
| dev | historical | 9 | 828 | 0.822 | 0.337 | 0.620 | 0.882 | M3_profil_cal_adj_semaine |
| oos | historical | 0 | 609 | 0.129 | 0.041 | 0.095 | 0.941 | M3_profil_cal_adj_semaine |
| oos | historical | 1 | 609 | 0.276 | 0.129 | 0.293 | 0.916 | M3_profil_cal_adj_semaine |
| oos | historical | 2 | 609 | 0.448 | 0.186 | 0.373 | 0.936 | M3_profil_cal_adj_semaine |
| oos | historical | 3 | 609 | 0.448 | 0.175 | 0.377 | 0.929 | M3_profil_cal_adj_semaine |
| oos | historical | 4 | 609 | 0.448 | 0.220 | 0.443 | 0.905 | M3_profil_cal_adj_semaine |
| oos | historical | 5 | 609 | 0.448 | 0.355 | 0.728 | 0.701 | M3_profil_cal_adj_semaine |
| oos | historical | 6 | 609 | 0.448 | 0.230 | 0.476 | 0.874 | M3_profil_cal_adj_semaine |
| oos | historical | 7 | 609 | 0.448 | 0.163 | 0.338 | 0.949 | M3_profil_cal_adj_semaine |
| oos | historical | 8 | 609 | 0.448 | 0.269 | 0.614 | 0.814 | M3_profil_cal_adj_semaine |
| oos | historical | 9 | 609 | 1.169 | 0.426 | 1.020 | 0.860 | M3_profil_cal_adj_semaine |
| oos | realtime | 0 | 609 | 0.129 | 0.041 | 0.095 | 0.941 | M3_profil_cal_adj_semaine |
| oos | realtime | 1 | 609 | 0.276 | 0.129 | 0.293 | 0.916 | M3_profil_cal_adj_semaine |
| oos | realtime | 2 | 609 | 0.448 | 0.186 | 0.373 | 0.936 | M3_profil_cal_adj_semaine |
| oos | realtime | 3 | 609 | 0.448 | 0.175 | 0.377 | 0.929 | M3_profil_cal_adj_semaine |
| oos | realtime | 4 | 609 | 0.448 | 0.220 | 0.443 | 0.905 | M3_profil_cal_adj_semaine |
| oos | realtime | 5 | 609 | 0.448 | 0.355 | 0.728 | 0.701 | M3_profil_cal_adj_semaine |
| oos | realtime | 6 | 609 | 0.448 | 0.230 | 0.476 | 0.874 | M3_profil_cal_adj_semaine |
| oos | realtime | 7 | 609 | 0.448 | 0.163 | 0.338 | 0.949 | M3_profil_cal_adj_semaine |
| oos | realtime | 8 | 609 | 0.448 | 0.269 | 0.614 | 0.814 | M3_profil_cal_adj_semaine |
| oos | realtime | 9 | 609 | 1.169 | 0.426 | 1.020 | 0.860 | M3_profil_cal_adj_semaine |


## 8. Semaines récupérables par année (P1 / P2 / P3)

| approach | start_year | tolerance | n_unit_weeks | observee_P1 | recuperable | trop_incertaine | garde_fou | semaine_vide | fermeture | tronquee_bord_grille | share_P1 | share_P2 | share_P3_weighted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| segment | 2019 | 0.250 | 142 | 0 | 0 | 0 | 0 | 0 | 0 | 142 | 0.000 | 0.000 | 0.000 |
| segment | 2019 | 0.500 | 142 | 0 | 0 | 0 | 0 | 0 | 0 | 142 | 0.000 | 0.000 | 0.000 |
| segment | 2019 | 0.750 | 142 | 0 | 0 | 0 | 0 | 0 | 0 | 142 | 0.000 | 0.000 | 0.000 |
| segment | 2019 | 1.000 | 142 | 0 | 0 | 0 | 0 | 0 | 0 | 142 | 0.000 | 0.000 | 0.000 |
| segment | 2019 | 1.500 | 142 | 0 | 0 | 0 | 0 | 0 | 0 | 142 | 0.000 | 0.000 | 0.000 |
| segment | 2020 | 0.250 | 7384 | 7039 | 9 | 65 | 9 | 64 | 198 | 0 | 0.953 | 0.954 | 0.961 |
| segment | 2020 | 0.500 | 7384 | 7039 | 36 | 38 | 9 | 64 | 198 | 0 | 0.953 | 0.958 | 0.961 |
| segment | 2020 | 0.750 | 7384 | 7039 | 61 | 13 | 9 | 64 | 198 | 0 | 0.953 | 0.962 | 0.961 |
| segment | 2020 | 1.000 | 7384 | 7039 | 62 | 12 | 9 | 64 | 198 | 0 | 0.953 | 0.962 | 0.961 |
| segment | 2020 | 1.500 | 7384 | 7039 | 62 | 12 | 9 | 64 | 198 | 0 | 0.953 | 0.962 | 0.961 |
| segment | 2021 | 0.250 | 7384 | 6826 | 16 | 106 | 19 | 54 | 363 | 0 | 0.924 | 0.927 | 0.938 |
| segment | 2021 | 0.500 | 7384 | 6826 | 83 | 39 | 19 | 54 | 363 | 0 | 0.924 | 0.936 | 0.938 |
| segment | 2021 | 0.750 | 7384 | 6826 | 108 | 14 | 19 | 54 | 363 | 0 | 0.924 | 0.939 | 0.938 |
| segment | 2021 | 1.000 | 7384 | 6826 | 108 | 14 | 19 | 54 | 363 | 0 | 0.924 | 0.939 | 0.938 |
| segment | 2021 | 1.500 | 7384 | 6826 | 108 | 14 | 19 | 54 | 363 | 0 | 0.924 | 0.939 | 0.938 |
| segment | 2022 | 0.250 | 7384 | 5596 | 16 | 796 | 4 | 176 | 796 | 0 | 0.758 | 0.760 | 0.843 |
| segment | 2022 | 0.500 | 7384 | 5596 | 538 | 274 | 4 | 176 | 796 | 0 | 0.758 | 0.831 | 0.843 |
| segment | 2022 | 0.750 | 7384 | 5596 | 663 | 149 | 4 | 176 | 796 | 0 | 0.758 | 0.848 | 0.843 |
| segment | 2022 | 1.000 | 7384 | 5596 | 665 | 147 | 4 | 176 | 796 | 0 | 0.758 | 0.848 | 0.843 |
| segment | 2022 | 1.500 | 7384 | 5596 | 665 | 147 | 4 | 176 | 796 | 0 | 0.758 | 0.848 | 0.843 |
| segment | 2023 | 0.250 | 7384 | 5631 | 13 | 305 | 16 | 98 | 1321 | 0 | 0.763 | 0.764 | 0.805 |
| segment | 2023 | 0.500 | 7384 | 5631 | 280 | 38 | 16 | 98 | 1321 | 0 | 0.763 | 0.801 | 0.805 |
| segment | 2023 | 0.750 | 7384 | 5631 | 312 | 6 | 16 | 98 | 1321 | 0 | 0.763 | 0.805 | 0.805 |
| segment | 2023 | 1.000 | 7384 | 5631 | 315 | 3 | 16 | 98 | 1321 | 0 | 0.763 | 0.805 | 0.805 |
| segment | 2023 | 1.500 | 7384 | 5631 | 315 | 3 | 16 | 98 | 1321 | 0 | 0.763 | 0.805 | 0.805 |
| segment | 2024 | 0.250 | 7526 | 6016 | 14 | 298 | 413 | 88 | 697 | 0 | 0.799 | 0.801 | 0.822 |
| segment | 2024 | 0.500 | 7526 | 6016 | 144 | 168 | 413 | 88 | 697 | 0 | 0.799 | 0.818 | 0.822 |
| segment | 2024 | 0.750 | 7526 | 6016 | 178 | 134 | 413 | 88 | 697 | 0 | 0.799 | 0.823 | 0.822 |
| segment | 2024 | 1.000 | 7526 | 6016 | 178 | 134 | 413 | 88 | 697 | 0 | 0.799 | 0.823 | 0.822 |
| segment | 2024 | 1.500 | 7526 | 6016 | 178 | 134 | 413 | 88 | 697 | 0 | 0.799 | 0.823 | 0.822 |
| segment | 2025 | 0.250 | 7384 | 6314 | 6 | 298 | 17 | 234 | 373 | 142 | 0.855 | 0.856 | 0.887 |
| segment | 2025 | 0.500 | 7384 | 6314 | 80 | 224 | 17 | 234 | 373 | 142 | 0.855 | 0.866 | 0.887 |
| segment | 2025 | 0.750 | 7384 | 6314 | 298 | 6 | 17 | 234 | 373 | 142 | 0.855 | 0.895 | 0.887 |
| segment | 2025 | 1.000 | 7384 | 6314 | 298 | 6 | 17 | 234 | 373 | 142 | 0.855 | 0.895 | 0.887 |
| segment | 2025 | 1.500 | 7384 | 6314 | 298 | 6 | 17 | 234 | 373 | 142 | 0.855 | 0.895 | 0.887 |
| ring | 2019 | 0.250 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0.000 | 0.000 | 0.000 |
| ring | 2019 | 0.500 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0.000 | 0.000 | 0.000 |
| ring | 2019 | 0.750 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0.000 | 0.000 | 0.000 |
| ring | 2019 | 1.000 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0.000 | 0.000 | 0.000 |
| ring | 2019 | 1.500 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0.000 | 0.000 | 0.000 |
| ring | 2020 | 0.250 | 104 | 98 | 6 | 0 | 0 | 0 | 0 | 0 | 0.942 | 1.000 | 1.000 |
| ring | 2020 | 0.500 | 104 | 98 | 6 | 0 | 0 | 0 | 0 | 0 | 0.942 | 1.000 | 1.000 |
| ring | 2020 | 0.750 | 104 | 98 | 6 | 0 | 0 | 0 | 0 | 0 | 0.942 | 1.000 | 1.000 |
| ring | 2020 | 1.000 | 104 | 98 | 6 | 0 | 0 | 0 | 0 | 0 | 0.942 | 1.000 | 1.000 |
| ring | 2020 | 1.500 | 104 | 98 | 6 | 0 | 0 | 0 | 0 | 0 | 0.942 | 1.000 | 1.000 |
| ring | 2021 | 0.250 | 104 | 91 | 13 | 0 | 0 | 0 | 0 | 0 | 0.875 | 1.000 | 1.000 |
| ring | 2021 | 0.500 | 104 | 91 | 13 | 0 | 0 | 0 | 0 | 0 | 0.875 | 1.000 | 1.000 |
| ring | 2021 | 0.750 | 104 | 91 | 13 | 0 | 0 | 0 | 0 | 0 | 0.875 | 1.000 | 1.000 |
| ring | 2021 | 1.000 | 104 | 91 | 13 | 0 | 0 | 0 | 0 | 0 | 0.875 | 1.000 | 1.000 |
| ring | 2021 | 1.500 | 104 | 91 | 13 | 0 | 0 | 0 | 0 | 0 | 0.875 | 1.000 | 1.000 |
| ring | 2022 | 0.250 | 104 | 72 | 30 | 0 | 0 | 2 | 0 | 0 | 0.692 | 0.981 | 0.981 |
| ring | 2022 | 0.500 | 104 | 72 | 30 | 0 | 0 | 2 | 0 | 0 | 0.692 | 0.981 | 0.981 |
| ring | 2022 | 0.750 | 104 | 72 | 30 | 0 | 0 | 2 | 0 | 0 | 0.692 | 0.981 | 0.981 |
| ring | 2022 | 1.000 | 104 | 72 | 30 | 0 | 0 | 2 | 0 | 0 | 0.692 | 0.981 | 0.981 |
| ring | 2022 | 1.500 | 104 | 72 | 30 | 0 | 0 | 2 | 0 | 0 | 0.692 | 0.981 | 0.981 |
| ring | 2023 | 0.250 | 104 | 53 | 51 | 0 | 0 | 0 | 0 | 0 | 0.510 | 1.000 | 1.000 |
| ring | 2023 | 0.500 | 104 | 53 | 51 | 0 | 0 | 0 | 0 | 0 | 0.510 | 1.000 | 1.000 |
| ring | 2023 | 0.750 | 104 | 53 | 51 | 0 | 0 | 0 | 0 | 0 | 0.510 | 1.000 | 1.000 |
| ring | 2023 | 1.000 | 104 | 53 | 51 | 0 | 0 | 0 | 0 | 0 | 0.510 | 1.000 | 1.000 |
| ring | 2023 | 1.500 | 104 | 53 | 51 | 0 | 0 | 0 | 0 | 0 | 0.510 | 1.000 | 1.000 |
| ring | 2024 | 0.250 | 106 | 75 | 25 | 0 | 6 | 0 | 0 | 0 | 0.708 | 0.943 | 0.943 |
| ring | 2024 | 0.500 | 106 | 75 | 25 | 0 | 6 | 0 | 0 | 0 | 0.708 | 0.943 | 0.943 |
| ring | 2024 | 0.750 | 106 | 75 | 25 | 0 | 6 | 0 | 0 | 0 | 0.708 | 0.943 | 0.943 |
| ring | 2024 | 1.000 | 106 | 75 | 25 | 0 | 6 | 0 | 0 | 0 | 0.708 | 0.943 | 0.943 |
| ring | 2024 | 1.500 | 106 | 75 | 25 | 0 | 6 | 0 | 0 | 0 | 0.708 | 0.943 | 0.943 |
| ring | 2025 | 0.250 | 104 | 91 | 11 | 0 | 0 | 0 | 0 | 2 | 0.875 | 0.981 | 0.981 |
| ring | 2025 | 0.500 | 104 | 91 | 11 | 0 | 0 | 0 | 0 | 2 | 0.875 | 0.981 | 0.981 |
| ring | 2025 | 0.750 | 104 | 91 | 11 | 0 | 0 | 0 | 0 | 2 | 0.875 | 0.981 | 0.981 |
| ring | 2025 | 1.000 | 104 | 91 | 11 | 0 | 0 | 0 | 0 | 2 | 0.875 | 0.981 | 0.981 |
| ring | 2025 | 1.500 | 104 | 91 | 11 | 0 | 0 | 0 | 0 | 2 | 0.875 | 0.981 | 0.981 |


## 9. Temps de calcul (mesuré pendant l'exécution)

| method | framework | seconds | n_items | microseconds_per_item |
|---|---|---|---|---|
| _fit_parameters | all | 306.888 | 426570 | 719.431 |
| _daily_methods_total | historical | 7.507 | 16846 | 445.614 |
| _daily_methods_total | realtime | 3.007 | 6865 | 438.046 |
| M3_profil_cal_adj_semaine | historical | 0.650 | 426570 | 1.524 |
| M1_profil_interp | historical | 0.602 | 426570 | 1.412 |
| M1_lineaire | historical | 0.581 | 426570 | 1.363 |
| M3_profil_cal_adj_jour | historical | 0.528 | 426570 | 1.237 |
| M1_profil_interp | realtime | 0.359 | 170487 | 2.105 |
| M1_lineaire | realtime | 0.354 | 170487 | 2.074 |
| M2_topcorr5 | historical | 0.305 | 426570 | 0.715 |
| M3_profil_cal_adj_semaine | realtime | 0.277 | 170487 | 1.626 |
| M2_d5_residcorr | historical | 0.265 | 426570 | 0.621 |
| M2_d5_invdist | historical | 0.235 | 426570 | 0.551 |
| M3_profil_cal_adj_jour | realtime | 0.226 | 170487 | 1.327 |
| M2_d5_uniform | historical | 0.210 | 426570 | 0.493 |
| M2_d5_rawcorr | historical | 0.210 | 426570 | 0.492 |
| M2_d4_uniform | historical | 0.193 | 426570 | 0.452 |
| M2_d4_invdist | historical | 0.188 | 426570 | 0.442 |
| M2_d4_rawcorr | historical | 0.181 | 426570 | 0.423 |
| M2_d4_residcorr | historical | 0.168 | 426570 | 0.394 |

_49 lignes au total : voir le CSV._


## Rappels de méthode et limites

- Paramètres ajustés sur 2020-2023 (masques retirés) ; variantes choisies sur 2020-2023 uniquement ; 2024-2025 sert de contrôle hors échantillon. Toute décision prise après lecture de 2024-2025 fait de ces années des données de développement.
- Cadre temps réel : cas 2024-2025 seulement ; données de la semaine cible et du passé ; pas de données postérieures à la fin de la semaine (+ `realtime_extra_days`).
- Les reconstructions ne servent jamais de vérité ; les moyennes journalières directes sont marquées `daily_direct` et leurs erreurs horaires `daily_shape_disaggregated`.
- Politiques P2/P3 : propositions d'étude, non intégrées au pipeline.


## Fichiers produits

- `00_qualite/coverage_definitions.csv`
- `00_qualite/coverage_verification_by_year.csv`
- `00_qualite/coverage_vs_pipeline_artifact.csv`
- `00_qualite/diagnosis_long_gaps_ge24h.csv`
- `00_qualite/diagnosis_ring_weeks_by_year.csv`
- `00_qualite/diagnosis_segment_contribution_by_year.csv`
- `00_qualite/diagnosis_segment_weeks_by_year.csv`
- `00_qualite/metadonnees_execution.json`
- `00_qualite/semaines_utilisables_par_annee.png`
- `01_typologie_interruptions/cercles_semaines_reels.csv`
- `01_typologie_interruptions/distribution_durees_interruptions.png`
- `01_typologie_interruptions/gaps_by_class_year_direction.csv`
- `01_typologie_interruptions/gaps_by_segment.csv`
- `01_typologie_interruptions/gaps_duration_distribution.csv`
- `01_typologie_interruptions/gaps_start_by_month_dow_hour.csv`
- `01_typologie_interruptions/missing_by_dow.csv`
- `01_typologie_interruptions/missing_by_hour.csv`
- `01_typologie_interruptions/missing_by_year.csv`
- `01_typologie_interruptions/missing_by_year_month.csv`
- `01_typologie_interruptions/part_manquante_par_mois.png`
- `01_typologie_interruptions/ring_week_reasons_by_year.csv`
- `01_typologie_interruptions/segment_days_by_class.csv`
- `01_typologie_interruptions/segment_week_reasons_by_year.csv`
- `01_typologie_interruptions/simultaneite_des_pannes.png`
- `01_typologie_interruptions/simultaneous_missing_share_hours.csv`
- `01_typologie_interruptions/simultaneous_outage_episodes.csv`
- `02_masquages/cas_par_scenario.csv`
- `02_masquages/scenarios.csv`
- `02_masquages/unites_eligibles.csv`
- `03_comparaison_methodes/comparaison_profondeurs_ponderations_spatiales.csv`
- `03_comparaison_methodes/criblage_rang_methodes_horaires.csv`
- `03_comparaison_methodes/mae_hebdo_scenario_x_methode.png`
- `03_comparaison_methodes/mae_selon_disponibilite_spatiale.png`
- `03_comparaison_methodes/meilleure_methode_par_scenario.csv`
- `03_comparaison_methodes/methodes_representatives.json`
- `03_comparaison_methodes/rang_methodes_dev_tous_scenarios.csv`
- `03_comparaison_methodes/temps_calcul.csv`
- `04_knn/comparaison_K_distances.png`
- `04_knn/comparaison_methodes_journalieres_journees_entieres.csv`
- `04_knn/criblage_rang_M2_journees_entieres.csv`
- `04_knn/criblage_rang_M6.csv`
- `04_knn/specifications_M6_M7.csv`
- `04_knn/variantes_retenues_criblage.json`
- `05_erreurs_hebdomadaires/analyse_conditionnelle.csv`
- `05_erreurs_hebdomadaires/mae_selon_duree_max_interruption.png`
- `05_erreurs_hebdomadaires/mae_selon_heures_manquantes.png`
- `05_erreurs_hebdomadaires/metriques_hebdo_global.csv`
- `05_erreurs_hebdomadaires/metriques_hebdo_par_famille.csv`
- `05_erreurs_hebdomadaires/metriques_hebdo_par_scenario.csv`
- `06_erreurs_journalieres/approche1_horaire_vs_approche2_directe_journees_manquantes.csv`
- `06_erreurs_journalieres/metriques_journalieres_par_famille.csv`
- `06_erreurs_journalieres/metriques_journalieres_par_scenario.csv`
- `07_erreurs_horaires/metriques_horaires_par_contexte.csv`
- `07_erreurs_horaires/metriques_horaires_par_scenario.csv`
- `08_fiabilite/compromis_precision_recuperation_cercles.png`
- `08_fiabilite/compromis_precision_recuperation_troncons.png`
- `08_fiabilite/ring_binned_model.csv`
- `08_fiabilite/ring_by_scenario.csv`
- `08_fiabilite/ring_calibration_binned.csv`
- `08_fiabilite/ring_indicator_spearman.csv`
- `08_fiabilite/ring_ridge_coefficients.csv`
- `08_fiabilite/ring_tradeoff_curves.csv`
- `08_fiabilite/segment_binned_model.csv`
- `08_fiabilite/segment_by_scenario.csv`
- `08_fiabilite/segment_calibration_binned.csv`
- `08_fiabilite/segment_indicator_spearman.csv`
- `08_fiabilite/segment_ridge_coefficients.csv`
- `08_fiabilite/segment_tradeoff_curves.csv`
- `09_semaines_recuperables/politiques_cercles_semaines.csv`
- `09_semaines_recuperables/politiques_ring_par_iso_year.csv`
- `09_semaines_recuperables/politiques_ring_par_start_year.csv`
- `09_semaines_recuperables/politiques_ring_par_start_year_direction.csv`
- `09_semaines_recuperables/politiques_segment_par_iso_year.csv`
- `09_semaines_recuperables/politiques_segment_par_start_year.csv`
- `09_semaines_recuperables/politiques_segment_par_start_year_direction.csv`
- `09_semaines_recuperables/politiques_segment_par_troncon.csv`
- `09_semaines_recuperables/semaines_utilisables_P1_P2_par_annee.png`
- `10_details/cas_masquage.parquet`
- `10_details/erreurs_hebdomadaires_par_cas.parquet`
- `10_details/erreurs_journalieres_par_cas.parquet`
- `10_details/interruptions_reelles.parquet`
- `10_details/politiques_troncons_semaines.parquet`
- `10_details/troncons_semaines_reels.parquet`
