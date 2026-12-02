# 🌿 Data-Driven Energy — Détection prédictive d'anomalies énergétiques (LeanOps & GreenOps)

Application de prédiction de consommation électrique horaire et de détection d'anomalies sur 3 bâtiments universitaires du 
dataset public **BDG2** (*Bear_education_Destiny*, *Bear_education_Liliana*, *Bear_education_Nanette*), conçue avec une 
architecture modulaire prête pour des données réelles de collectivités ou de bailleurs sociaux.

---

## 🏗️ Architecture & Choix techniques

1. **Ingestion & Qualité des données (`src/eda.py`, `src/etl.py`) :**
   - Traitement de **52 632 relevés horaires bruts** et interpolation des températures manquantes.
   - Validation de schéma stricte via **Pandera** et mise en quarantaine de **5 346 lignes défectueuses** dans une *Dead Letter 
Queue* (`data/rejected/rejected_records.csv`).
   - Création des variables calendaires et historiques (`lag_24h`, `rolling_mean_24h`), produisant **47 214 lignes propres**.
2. **Modélisation frugale & Tracking MLflow (`src/train.py`) :**
   - Entraînement chronologique (80 % passé / 20 % futur) d'un modèle léger **LightGBM** tracé avec **MLflow** (`MAE = 12.58 
kWh`, `RMSE = 18.83 kWh`).
3. **Comparaison de 3 méthodes de détection d'anomalies (sur 9 443 relevés de test) :**
   - **Z-Score ($2.5\,\sigma$)** : `231` anomalies détectées (sensible aux pics ponctuels).
   - **IQR Robuste** : `131` anomalies détectées (approche conservatrice limitant les fausses alertes).
   - **Isolation Forest** : `238` anomalies détectées (approche multivariée intégrant résidu, température, heure et 
consommation).
4. **Restitution & Inférence (`app.py`, `src/api.py`) :**
   - Dashboard interactif **Streamlit + Plotly** (sélection de bâtiment, comparaison des méthodes d'anomalies, journal 
d'alertes et simulateur d'inférence en direct).
   - API REST **FastAPI** (`src/api.py`) exposant le modèle entraîné (`models/lgbm_energy.joblib`).

---

## Pré-requis

- **Docker** : recommandé pour encapsuler et lancer l'application dans un environnement reproductible.
- **Python 3.10+** avec **`uv`** ou **`venv` + `pip`** pour une exécution locale.
- **Dépendances figées (`requirements.txt`)** : les versions des librairies (notamment **LightGBM** et l'écosystème 
data/API/dashboard) sont figées pour éviter les erreurs de compatibilité.

---

## ⚙️ Installation & Configuration en local

Le jeu de données prêt à l'emploi (`data/processed/predictions.csv`) et le modèle entraîné (`models/lgbm_energy.joblib`) sont 
**inclus dans le dépôt** pour permettre un démarrage immédiat après clonage.

### 1. Cloner le dépôt et configurer `.env`

```bash
git clone [https://github.com/Roy6449/pfe-greenops-energy.git](https://github.com/Roy6449/pfe-greenops-energy.git)
cd pfe-greenops-energy

# Copier le modèle de variables d'environnement et l'adapter si besoin
cp .env_exemple .env
