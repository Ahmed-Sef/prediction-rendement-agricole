# 🌾 Prédiction du Rendement Agricole — Agriculture Data Science

## 📋 Le problème métier

Un agriculteur veut estimer le rendement de sa parcelle (en tonnes par hectare) **avant la récolte**, à partir de données accessibles : pluviométrie, température, humidité du sol, engrais. Cela permet de planifier la main-d'œuvre, le stockage et les ventes anticipées.

**Particularité de ce projet** : c'est un problème de **régression** — on prédit un **nombre** (5.3 t/ha), pas une catégorie (malade/sain). Nouvelles métriques (MAE, RMSE, R²), nouveaux modèles (LinearRegression, RandomForestRegressor).

## 📊 Le dataset

| Caractéristique | Valeur |
|---|---|
| Parcelles | 50 |
| Variables | 4 (Pluie_mm, Temperee_C, Humidite_sol, Engrais_kg_ha) |
| Cible | Rendement_t_ha (tonnes par hectare, nombre continu) |
| Valeurs manquantes / doublons | 0 |

Toutes les colonnes sont numériques — pas d'encodage nécessaire.

## 🛠 Méthodologie

1. **Exploration** : statistiques descriptives, corrélations avec le rendement
2. **Visualisation** : nuages de points des 4 variables contre le rendement
3. **Préparation** : split train/test 80/20 (sans stratify — pas de classes en régression), StandardScaler
4. **Modélisation** : LinearRegression + RandomForestRegressor (100 arbres)
5. **Évaluation** : MAE, RMSE, R² + graphique prédictions vs réalité
6. **Interprétation** : coefficients linéaires vs importance des variables

## 📈 Exploration : les facteurs du rendement

Corrélations avec le rendement :

| Variable | Corrélation | Lecture |
|---|---|---|
| Engrais | +0.99 | Plus d'engrais → rendement en hausse |
| Pluie | +0.99 | Plus d'eau → rendement en hausse |
| Humidité du sol | +0.99 | Découle de la pluie (redondante) |
| **Température** | **−0.96** | Plus chaud → rendement en **baisse** (relation inverse) |

### Nuages de points
Les 4 relations sont quasi linéaires — les points forment des lignes.
![Nuages de points](images/01_nuages_points.png)

## 🤖 Résultats

| Modèle | MAE | RMSE | R² |
|---|---|---|---|
| **Régression Linéaire** | **0.135** | **0.156** | **0.992** |
| Random Forest | 0.157 | 0.188 | 0.989 |

- **MAE = 0.135 t/ha** : le modèle se trompe en moyenne de ~135 kg par hectare — précision excellente pour un agriculteur.
- **R² = 0.992** : 99.2 % des différences de rendement entre parcelles sont expliquées.
- **Leçon** : le modèle simple (linéaire) bat le Random Forest ici, car les relations sont quasi parfaitement linéaires. Toujours comparer, ne jamais supposer que "plus complexe = meilleur".

### ⚠️ Lecture critique
Un R² de 0.99 vient de la construction du dataset (corrélations de 0.99 dès le départ). En agriculture réelle, un R² de 0.7-0.85 serait déjà très bon : le rendement dépend de nombreux facteurs non mesurés (ravageurs, maladies, qualité des semences, pratiques culturales).

### Prédictions vs réalité
Les points des deux modèles collent à la diagonale (prédiction parfaite). Détail fin : la régression linéaire surestime légèrement (points au-dessus), le Random Forest sous-estime légèrement (points en dessous).
![Prédictions vs réalité](images/02_predictions_vs_realite.png)

## 🔍 Interprétation : multicolinéarité

**Le piège des coefficients linéaires** : la régression attribuait à la température un coefficient légèrement **positif** (+0.082), alors que sa corrélation est fortement **négative** (−0.96) !

**Explication** : Pluie, Humidité et Température racontent la même information (le climat de la parcelle). En présence de ces variables redondantes (multicolinéarité), la régression répartit le crédit de façon imprévisible — comme un juge devant 3 témoins qui racontent la même histoire : chaque témoignage individuel devient peu fiable, mais le récit global reste solide. **Les prédictions restent excellentes ; ce sont les coefficients individuels qui perdent leur sens.**

**Le Random Forest, insensible à ce piège**, donne un classement cohérent :

| Rang | Variable | Importance |
|---|---|---|
| 1 | Pluie | 0.382 |
| 2 | Engrais | 0.321 |
| 3 | Humidité du sol | 0.196 |
| 4 | Température | 0.101 |

**Message métier** : les leviers prioritaires du rendement sont l'**irrigation** et la **fertilisation**.
![Importance des variables](images/03_importance_variables.png)

## 🧠 Ce que le projet illustre

- **Régression vs classification** : prédire un nombre change les modèles (Regressor), les métriques (MAE/RMSE/R²) et les graphiques (nuages de points, diagonale)
- **Multicolinéarité** : des variables corrélées entre elles rendent les coefficients linéaires peu fiables sans nuire aux prédictions
- **Parcimonie** : un modèle simple peut battre un modèle complexe quand les relations sont linéaires
- **Esprit critique** : interpréter un R² élevé selon le contexte des données

## ⚠️ Limites

- 50 parcelles : résultats indicatifs, métriques instables
- Relations artificiellement nettes (corrélations ~0.99) par rapport à la réalité agricole
- Pas d'usage réel : outil pédagogique

## 🚀 Reproduire le projet

```bash
pip install -r requirements.txt
python rendement_prediction.py
```

Les graphiques sont générés dans `images/`.

## 👤 Auteur

**Hamada Sefiatti** — Étudiant Data Science & IoT.

Projets liés :
- [Détection de fraude bancaire](https://github.com/Ahmed-Sef/fraude-bancaire)
- [Prédiction du diabète](https://github.com/Ahmed-Sef/prediction-diabete)
- [Prédiction du churn télécom](https://github.com/Ahmed-Sef/telecom-churn-prediction)