# MLOps Recommender - Systeme de recommandation de films

Projet realise dans le cadre des TP 1 et 2 de MLOps.
Il s'agit d'un systeme de recommandation de films base sur le dataset
[MovieLens 1M](https://grouplens.org/datasets/movielens/1m/).

Le projet utilise Git pour le code, DVC pour les donnees et le pipeline,
et MLflow pour suivre les experiences.

## Structure du projet

```
mlops-recommender/
├── src/
│   ├── data/          # chargement et nettoyage des donnees
│   ├── features/      # preparation des features
│   ├── models/        # entrainement et evaluation
│   ├── serving/       # API de prediction
│   └── monitoring/    # suivi du modele en production
├── data/
│   ├── raw/           # donnees brutes (gerees par DVC)
│   ├── processed/     # donnees nettoyees
│   └── features/      # donnees finales pour les modeles
├── models/            # modeles entraines
├── tests/             # tests unitaires et d'integration
├── configs/           # fichiers de configuration
├── notebooks/         # analyse exploratoire
├── .github/workflows/ # GitHub Actions
├── dvc.yaml           # pipeline DVC
└── ml_canvas.yaml     # ML Canvas du projet
```

## Installation

```bash
git clone https://github.com/Votre_Username/mlops-recommender.git
cd mlops-recommender

python -m venv venv
source venv/bin/activate        # Linux / Mac
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

## Telecharger les donnees

```bash
wget https://files.grouplens.org/datasets/movielens/ml-1m.zip
unzip ml-1m.zip -d data/raw/
```

## Lancer le projet

Pipeline TP 1 :

```bash
python src/data/load_data.py
python src/models/train.py
```

Pipeline DVC (TP 2) :

```bash
dvc repro
dvc dag
dvc metrics show
```

## Tests

```bash
pytest
```

## ML Canvas

Le ML Canvas du projet est dans le fichier `ml_canvas.yaml`.
