# Détection de fraude à la carte bancaire en temps réel

Mini-projet 17 du module « Déploiement d'applications intelligentes » (EMSI, 2026-2027).

Le service note chaque paiement en quelques millisecondes. Au-dessus d'un seuil fixé par la capacité de
l'équipe de contrôle (200 alertes par jour), le paiement est suspendu et part en revue humaine avec ses
trois motifs principaux. Le modèle ne bloque jamais seul une carte.

Le compte rendu et le guide de déploiement pas à pas (Windows) sont dans `docs/` ; ce fichier résume les commandes.

## Démarrage rapide (Windows, PowerShell)

```powershell
py -3.11 -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env          # puis changer API_KEY et PSEUDO_SALT
dvc pull                        # ou : placer creditcard.csv dans data\raw\
dvc repro                       # préparer, entraîner (15 runs), promouvoir, évaluer, expliquer
python -m src.automl            # FLAML et H2O contre la référence
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
uvicorn api.main:app --port 8000
python -m flask --app web.app run --port 5000
pytest -q
```

## Arborescence

| Dossier | Contenu |
|---|---|
| `src/` | préparation, entraînement, promotion, évaluation, AutoML, explicabilité, surveillance |
| `api/` | service FastAPI : validation, clé d'API, motifs SHAP, journal pseudonymisé |
| `web/` | console Flask des analystes : analyse, file de revue, surveillance |
| `mobile/` | application Expo des analystes, avec file d'avis hors ligne |
| `flows/` | flux Prefect quotidien : dérive, réentraînement, promotion ou maintien |
| `k8s/` | manifestes Kubernetes (kind) |
| `tests/` | 19 tests pytest |
| `scripts/charge.py` | mesure de latence sous charge |
| `reports/` | métriques, graphiques, fiche modèle |

## Données

« Credit Card Fraud Detection », ULB Machine Learning Group et Worldline : 284 807 transactions
de septembre 2013, dont 492 fraudes. Licence ODbL. Copie utilisée :
`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`
(MD5 e90efcb83d69faf99fcab8b0255024de), identique au fichier Kaggle `mlg-ulb/creditcardfraud`.
Le fichier n'est pas dans Git : DVC le versionne.

## Usage d'un assistant d'IA

Déclaration demandée par l'annexe B du sujet : un assistant d'IA a servi à écrire le squelette
du code, les tests, les manifestes et une première version du rapport. Chaque résultat chiffré du
rapport vient d'une exécution réelle du code de ce dépôt.

Aucun notebook public n'a été repris : le code de modélisation a été écrit pour ce projet. Les seules
sources externes sont le jeu de données ULB/Worldline cité plus haut et la documentation des bibliothèques.
