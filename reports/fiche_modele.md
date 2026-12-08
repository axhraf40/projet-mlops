# Fiche modèle : fraude-carte v2

## Usage prévu
Classer chaque paiement par carte selon son risque de fraude. Au-dessus du seuil (0.7587),
la transaction est suspendue et envoyée à un analyste, qui confirme ou libère le paiement.
Le modèle ne bloque jamais seul une carte ni un client.

## Usages interdits
- Refuser un crédit, résilier un compte ou noter un client.
- Décider sans revue humaine.
- Appliquer le modèle à une autre banque ou une autre période sans nouvelle validation.

## Données
Jeu « Credit Card Fraud Detection » (ULB, Worldline), 284 807 transactions de porteurs européens sur
deux jours de septembre 2013, dont 492 fraudes. Les variables V1 à V28 sont des composantes ACP
anonymisées par l'émetteur ; seuls Time et Amount sont en clair. Licence ODbL (base de données ouverte).
Découpage temporel : 60 % d'entraînement, 20 % de validation, 20 % de test (les dernières heures).

## Modèle
Famille : hist_gb_pondere. Pré-traitement : heure de la journée, log du montant, standardisation.
Seuil fixé par le budget d'alertes : 200 alertes par jour.

## Performances sur le test (distribution réelle, 74 fraudes)
- PR-AUC : 0.786 ; ROC-AUC : 0.987
- Au seuil du budget : 57 fraudes détectées sur 74 (rappel 77.0%),
  précision 67.9%, 263 alertes par jour.
- Montant de fraude intercepté : 5090 sur 7728.

## Explicabilité
Variables les plus influentes (SHAP) : V14, V4, V8, V12, heure. Chaque alerte de l'API porte ses trois motifs principaux.

## Écarts entre groupes
Aucune donnée sur la personne. Écarts mesurés entre groupes de transactions :
- soirée / après-midi : écart de rappel 0.06, écart de faux positifs 0.0001
- petit / gros montant : écart de rappel 0.12, écart de faux positifs 0.0006

## Limites
- 474 fraudes au total après dédoublonnage, dont 74 dans le test : un écart d'une fraude change le rappel de 1,4 point.
- Deux jours de données seulement : aucune saisonnalité, aucun week-end.
- Les composantes ACP ne sont pas interprétables par un analyste ; les motifs en V14 ou V4
  indiquent où regarder, pas pourquoi.

## Protection des données (loi 09-08)
Le jeu ne contient ni numéro de carte ni identité. L'API ne journalise que le score, la décision,
la version du modèle et un identifiant de transaction haché ; aucune donnée brute n'est conservée.
