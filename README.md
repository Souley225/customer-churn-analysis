# Risque de départ client

Un opérateur télécom perd un quart de ses clients. Ce projet estime le risque de départ de chacun, montre **pourquoi** ce risque est élevé ou faible, et compare les offres possibles.

**[Tester la démo](https://customer-churn-project-zv7e.onrender.com/)** (le premier chargement peut prendre une minute si l'application est en veille)

## Ce que montre l'application

| Page | Question |
| --- | --- |
| Scorer un client | Quel est son risque, d'où vient-il, et comment change-t-il avec chaque offre ? |
| Scorer un fichier | Quel est le score de chaque client d'un fichier CSV, et pourquoi ? |
| Qui appeler | Selon le nombre d'appels possibles, quels clients choisir, et combien d'appels sont rentables ? |
| Où ça part | Quels contrats, quels services et quelle ancienneté concentrent le revenu perdu ? |
| Le projet | Les prédictions sont-elles justes, comment marche le modèle et comment est-il mis en ligne ? |

Les deux pages de score attendent une action : on remplit la fiche d'un client et on demande la prédiction, ou on envoie un fichier. Un client d'exemple et un fichier de 1 409 clients de test permettent d'essayer sans données. Les deux pages d'analyse, « Qui appeler » et « Où ça part », montrent ces clients de test tant qu'aucun fichier n'est chargé. Les scores et la liste d'appels se téléchargent en CSV.

## Résultats

Mesures sur 1 409 clients de test :

| | Version précédente | Version actuelle |
| --- | --- | --- |
| Risque moyen annoncé (départs réels : 26,5 %) | 41,9 % | **26,7 %** |
| Erreur des probabilités (score de Brier, plus bas = mieux) | 0,166 | **0,136** |
| Qualité du classement (AUC) | 0,844 | 0,846 |

En contactant les 20 % de clients les plus risqués, on touche 51 % de ceux qui vont partir. En les classant par revenu menacé, la même liste couvre 55 % du revenu perdu.

Les clients fibre sans engagement représentent 40 % du revenu et 70 % du revenu perdu.

## Méthode

**Le modèle** est une régression logistique sur 14 caractéristiques du client et son ancienneté, avec une courbe pour l'ancienneté car le risque chute surtout pendant les premiers mois. En validation croisée, LightGBM ne fait pas mieux (AUC de 0,846 contre 0,849).

**Les explications** sont exactes. La régression additionne un effet par variable : on compare chaque effet à sa moyenne, puis on convertit l'écart en points de probabilité. La somme des barres est égale à la différence entre le risque du client et celui du client au profil moyen, et un test le vérifie.

**Les variables écartées** sont les montants facturés, qui découlent des services et de l'ancienneté, le sexe et la vie en couple. Les retirer ne dégrade pas les prédictions.

### Limites

- Le modèle décrit des associations. Les clients avec un contrat de deux ans partent moins, mais rien ne prouve qu'en proposer un à un client risqué le retiendrait autant. Il faudrait tester l'offre sur deux groupes tirés au sort.
- Les données sont une photo d'un seul trimestre, sans date : on ne peut pas vérifier que le modèle reste juste dans le temps.

## Lancer le projet

Python 3.11 ou plus.

```bash
pip install -r requirements-dev.txt

python -m src.data        # télécharge les données
python -m src.model       # entraîne le modèle
python -m src.evaluate    # mesure ses résultats
python -m src.portfolio   # prépare les clients de test pour l'interface
pytest

streamlit run src/ui/app.py    # interface
uvicorn src.api:app            # API, documentation sur http://localhost:8000/docs
```

L'API reçoit une liste de clients sur `POST /predict` et renvoie, pour chacun, le risque et l'effet de chaque variable :

```json
[
  {
    "churn_probability": 0.47,
    "risk": "modéré",
    "factors": [{"description": "Ancienneté : 5 mois", "effect": 0.15}]
  }
]
```

| Fichier | Rôle |
| --- | --- |
| `src/data.py` | données, contrôle des valeurs, libellés |
| `src/model.py` | modèle, explications, comparaison des offres |
| `src/evaluate.py` | mesures sur les clients de test |
| `src/portfolio.py` | priorités d'appel, revenu menacé, pertes par groupe |
| `src/api.py`, `src/ui/app.py` | API FastAPI et interface Streamlit |

## Données et licence

Jeu de données [Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) publié par IBM : 7 043 clients d'un opérateur fictif en Californie, sous licence Apache 2.0. `python -m src.data` télécharge le fichier complet ; les 1 409 clients de test sont fournis dans `data/portfolio.csv`. Le code est sous licence [MIT](LICENSE).
