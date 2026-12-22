# Détection de fraude à la carte bancaire en temps réel

Mini-projet 17 du module « Déploiement d'applications intelligentes » (EMSI, 2026-2027).
Binôme : BOUHMALA Achraf et LAMSALLEM Mohamed Nizar.

Un terminal de paiement envoie une transaction à l'API. L'API renvoie un score de risque en moins de
15 ms. Au-dessus d'un seuil, le paiement est suspendu et part dans une file de revue avec ses trois
motifs principaux. Un analyste décide ensuite « fraude » ou « légitime », depuis la console web ou
depuis son téléphone. Le modèle ne bloque jamais une carte seul.

![Console web : un paiement suspendu à 98,3 %, avec les trois variables qui ont fait monter le score](docs/captures/web-analyse.png)

## Captures d'écran

| | |
|---|---|
| ![File de revue](docs/captures/web-file-de-revue.png) | ![Paiement accepté](docs/captures/web-paiement-accepte.png) |
| **File de revue** : les paiements suspendus, l'identifiant haché, le score, les motifs et les boutons de décision. | **Paiement accepté** : score de 0,5 %, sous le seuil de 75,9 %, calculé en 5 ms. |
| ![Transaction invalide](docs/captures/web-transaction-invalide.png) | ![API hors ligne](docs/captures/web-api-hors-ligne.png) |
| **Transaction invalide** : l'API refuse un montant négatif et liste les champs manquants (erreur 422). | **API hors ligne** : la console prévient l'analyste et ne prend aucune décision automatique. |
| ![Surveillance](docs/captures/web-surveillance.png) | ![Registre MLflow](docs/captures/mlflow-registre.png) |
| **Surveillance** : PSI par variable, décision du dernier contrôle et historique. | **Registre MLflow** : versions du modèle `fraude-carte` et alias `champion` / `challenger`. |

<p>
  <img src="docs/captures/mobile-hors-ligne.png" width="74%" alt="Application mobile : file de revue, hors ligne, retour du réseau">
  <img src="docs/captures/mobile-reglages.png" width="24%" alt="Application mobile : réglages">
</p>

**Application mobile** : la file de revue, le mode hors ligne (avis gardé sur le téléphone), l'envoi au
retour du réseau, et l'écran des réglages (adresse de l'API et clé masquée).

![Workflow Orange](docs/captures/orange-workflow.png)

**Exploration dans Orange** : sur 10 000 paiements (toutes les fraudes gardées), un arbre de
décision et une régression logistique sont entraînés sur les plus anciens et testés sur les plus
récents. La régression logistique atteint un rappel de 0,811 et une AUC de 0,980. L'échantillon
contient 4 % de fraudes au lieu de 0,17 %, donc ces chiffres ne se comparent pas à ceux du modèle en
service.

## Le problème

Le jeu de données contient 284 807 paiements, dont 492 fraudes (0,17 %). Un modèle qui répond
« légitime » à tout a 99,87 % d'exactitude et ne détecte aucune fraude. L'exactitude ne dit donc rien
ici. Nous mesurons le rappel (part des fraudes attrapées), la PR-AUC et le montant intercepté.

Le seuil ne vient pas d'une valeur par défaut comme 0,5. Il vient de la capacité de l'équipe de
contrôle : 200 alertes par jour. Nous avons choisi le seuil sur la validation pour rester dans ce
budget, puis nous l'avons gardé tel quel pour le test.

## Résultats sur le test

Le test contient les 20 % de paiements les plus récents. Le modèle ne les a jamais vus pendant
l'entraînement ni pendant le choix du seuil.

| Mesure | Valeur |
|---|---|
| Modèle en service | `fraude-carte` v2, HistGradientBoosting pondéré |
| Seuil d'alerte | 0,7587 |
| PR-AUC / ROC-AUC | 0,786 / 0,987 |
| Fraudes détectées | 57 sur 74 (rappel 77 %) |
| Précision des alertes | 68 % (84 alertes) |
| Montant de fraude intercepté | 5 090 € sur 7 728 € (66 %) |
| Latence serveur à 50 requêtes/s | p50 7,5 ms, p95 11,5 ms (budget 100 ms) |

Une règle « bloquer les plus gros montants » avec le même nombre d'alertes n'attrape aucune des
74 fraudes.

Un point reste ouvert : en soirée, le volume monte à 263 alertes par jour, soit 32 % au-dessus du
budget. Le contrôle de dérive le signale et propose un réentraînement.

## Comment on suit les modèles

MLflow garde les 39 runs : le balayage manuel, FLAML, H2O AutoML et la référence en régression
logistique. Le registre porte deux alias, `champion` (le modèle en service) et `challenger`. Un
challenger ne remplace le champion que s'il fait mieux sur le même jeu de validation.

![Runs de l'expérience fraude-carte dans MLflow](docs/captures/mlflow-runs.png)

![Registre MLflow avec les alias champion et challenger](docs/captures/mlflow-registre.png)

| Approche | PR-AUC (validation) |
|---|---|
| Référence : régression logistique | 0,646 |
| FLAML (LightGBM) | 0,726 |
| H2O AutoML (forêt aléatoire) | 0,744 |
| Balayage manuel (HistGradientBoosting pondéré) | 0,788 |

DVC rejoue toute la chaîne avec `dvc repro` : préparation, entraînement, promotion, évaluation et
explications. Les données brutes sont versionnées par DVC, pas par Git.

## Pourquoi le modèle a donné ce score

SHAP donne l'importance globale des variables. V14 et V4 pèsent le plus. Pour chaque paiement
suspendu, l'API renvoie les trois variables qui ont le plus poussé le score vers « fraude ». LIME
sert à vérifier ces motifs sur un cas précis. Fairlearn compare le rappel par tranche de montant :
82 % sous 10 €, 73 % de 10 à 100 €, 67 % au-dessus de 100 €. La fiche modèle est dans
`reports/fiche_modele.md`.

<p>
  <img src="reports/shap_global.png" width="49%" alt="Importance globale SHAP">
  <img src="reports/equite.png" width="49%" alt="Rappel par tranche de montant">
</p>

## Les applications des analystes

La console web Flask a trois pages : analyser un paiement, traiter la file de revue, suivre la dérive.

![Page Surveillance : PSI par variable, décision du dernier contrôle et historique](docs/captures/web-surveillance.png)

L'application mobile Expo affiche la même file de revue. Sans réseau, elle garde les avis sur le
téléphone et les envoie au retour de la connexion.

![Application mobile : file de revue, mode hors ligne, puis envoi au retour du réseau](docs/captures/mobile-hors-ligne.png)

## Dérive et réentraînement

Un flux Prefect tourne chaque jour à 6 h. Il calcule le PSI des variables principales et le volume
d'alertes. Si un seuil est dépassé, il réentraîne un challenger sur la fenêtre récente. Le challenger
est promu s'il bat le champion ; sinon le champion reste en place. `python -m src.promote --rollback` remet la version précédente
en service.

![Simulation de dérive : le PSI dépasse le seuil et déclenche le réentraînement](reports/derive_simulee.png)

## Déploiement

L'API FastAPI vérifie le format de chaque transaction (422 si un champ manque) et exige l'en-tête
`X-API-Key` (401 sans clé). Le journal ne garde que l'identifiant de transaction haché avec un sel
secret, et aucune donnée de carte (loi 09-08). Docker construit deux images, l'API et la console. Les manifestes `k8s/` les
déploient sur un cluster kind : 2 répliques de l'API sur le port 30080, la console sur le 30050. Les
sorties de `kubectl` sont dans `reports/k8s/`. GitHub Actions lance les 19 tests et construit l'image
à chaque push.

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

Le fichier `.env` contient la clé d'API et le sel de pseudonymisation. Il n'est pas versionné :
seul `.env.example`, avec des valeurs à remplacer, est dans le dépôt.

Le guide pas à pas, le compte rendu et la présentation sont dans `docs/`.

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
| `docs/` | compte rendu, guides, présentation, captures |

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
