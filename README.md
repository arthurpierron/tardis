# 🚄 TARDIS

Bienvenue dans **TARDIS**, un projet de data science pour prédire les retards de train en France, développé dans le cadre du service d'analyse de données de la SNCF.

## 🎯 OBJECTIF
Analyser les données historiques de retards, construire un modèle de prédiction performant, et créer un tableau de bord interactif permettant aux usagers de visualiser les retards et d’anticiper leur impact sur leurs trajets.

## 📁 STRUCTURE DU PROJET
- `tardis_eda.ipynb` : Notebook Jupyter pour l'analyse exploratoire et le nettoyage des données (input: `dataset.csv`, output: `cleaned_dataset.csv`)
- `tardis_model.ipynb` : Notebook Jupyter pour l'entraînement des modèles prédictifs
- `tardis_dashboard.py` : Application Streamlit interactive
- `requirements.txt` : Dépendances Python du projet

## 🛠️ TECHNOLOGIES
- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- scikit-learn
- Streamlit
- Ruff (formatteur de code)

## 🚀 UTILISATION

### EXPLORATION ET NETTOYAGE
- Ouvrir et exécuter `tardis_eda.ipynb`

### LANCEMENT DU TABLEAU DE BORD
```bash
streamlit run tardis_dashboard.py
```

## 📊 FONCTIONNALITÉS DU DASHBOARD
- Visualisation des distributions de retards
- Statistiques globales (retards moyens, taux de ponctualité, etc.)
- Prédictions en temps réel via modèle intégré
- Interface interactive et accessible aux non-techniciens
