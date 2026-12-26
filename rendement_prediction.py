import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
os.makedirs("images", exist_ok=True)

df = pd.read_csv('rendement.csv')

print("Forme du dataset :", df.shape)
print("\nPremieres lignes :")
print(df.head())
print("\nTypes de colonnes :")
print(df.dtypes)
print("\nValeurs manquantes :")
print(df.isnull().sum())
print("\nStatistiques descriptives :")
print(df.describe())

# Verifier les doublons
print("\nNombre de doublons :")
print(df.duplicated().sum())

# Correlations avec le rendement
print("\nCorrelations avec le rendement :")
print(df.corr()['Rendement_t_ha'].drop('Rendement_t_ha').sort_values(ascending=False))

# Nuages de points des 4 variables contre le rendement
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
variables = ['Pluie_mm', 'Temperee_C', 'Humidite_sol', 'Engrais_kg_ha']

for i, col in enumerate(variables):
    ax = axes[i // 2, i % 2]
    ax.scatter(df[col], df['Rendement_t_ha'], alpha=0.6, color='steelblue')
    ax.set_xlabel(col)
    ax.set_ylabel('Rendement (t/ha)')
    ax.set_title('Rendement vs ' + col)

plt.tight_layout()
plt.savefig('images/01_nuages_points.png', dpi=100, bbox_inches='tight')
plt.close()
print("\nGraphique sauvegarde : images/01_nuages_points.png")

# Separation des variables et de la cible
X = df.drop('Rendement_t_ha', axis=1)
y = df['Rendement_t_ha']
print("\nForme de X :", X.shape)
print("Forme de y :", y.shape)

# Decoupage train/test (pas de stratify : pas de classes en regression)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("\nTaille train :", X_train.shape)
print("Taille test :", X_test.shape)

# Scaling des variables
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("\nScaling applique sur toutes les colonnes de X")

# Modele 1 : Regression Lineaire
lin_model = LinearRegression()
lin_model.fit(X_train_scaled, y_train)
print("\nModele Regression Lineaire entraine")

# Modele 2 : Random Forest Regressor
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)
print("Modele Random Forest Regressor entraine")

# Coefficients de la regression lineaire
print("\nCoefficients de la regression lineaire :")
for nom, coef in zip(X.columns, lin_model.coef_):
    print(nom, ":", round(coef, 3))

# Predictions sur le test
y_pred_lin = lin_model.predict(X_test_scaled)
y_pred_rf = rf_model.predict(X_test_scaled)

# Metriques de regression
for nom, y_pred in [("Regression Lineaire", y_pred_lin), ("Random Forest", y_pred_rf)]:
    print("\n=====", nom, "=====")
    print("MAE  :", round(mean_absolute_error(y_test, y_pred), 3))
    print("RMSE :", round(np.sqrt(mean_squared_error(y_test, y_pred)), 3))
    print("R2   :", round(r2_score(y_test, y_pred), 3))

# Graphique predictions vs realite
plt.figure(figsize=(8, 8))
plt.scatter(y_test, y_pred_lin, color='steelblue', alpha=0.7, label='Regression Lineaire')
plt.scatter(y_test, y_pred_rf, color='darkorange', alpha=0.7, label='Random Forest')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linestyle='--', label='Prediction parfaite')
plt.xlabel('Rendement predit (t/ha)')
plt.ylabel('Rendement reel (t/ha)')
plt.title('Predictions vs Realite')
plt.legend()
plt.savefig('images/02_predictions_vs_realite.png', dpi=100, bbox_inches='tight')
plt.close()
print("\nGraphique sauvegarde : images/02_predictions_vs_realite.png")

# Importance des variables (Random Forest)
importances = rf_model.feature_importances_
noms_variables = X.columns

plt.figure(figsize=(8, 5))
sns.barplot(x=importances, y=noms_variables, color='steelblue')
plt.xlabel('Importance')
plt.ylabel('Variable')
plt.title('Importance des variables - Random Forest')
plt.savefig('images/03_importance_variables.png', dpi=100, bbox_inches='tight')
plt.close()
print("\nGraphique sauvegarde : images/03_importance_variables.png")

# Affichage trie
for nom, imp in sorted(zip(noms_variables, importances), key=lambda x: x[1], reverse=True):
    print(nom, ":", round(imp, 3))
