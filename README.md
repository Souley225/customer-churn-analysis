# Risque de départ client

Un opérateur télécom perd un quart de ses clients. Ce projet estime le risque de départ de chacun, montre **pourquoi** ce risque est élevé ou faible, et compare les offres possibles.

**[Tester la démo](https://customer-churn-project-zv7e.onrender.com/)** (le premier chargement peut prendre une minute si l'application est en veille)

## Ce que montre l'application

- **Un client** : son risque, les points que chaque caractéristique ajoute ou retire, et le risque prévu avec chaque offre (contrat d'un an, paiement automatique, etc.).
- **Un fichier** : une liste de clients classés du plus au moins risqué, avec le premier facteur de risque de chacun.
- **Ce que le modèle a appris** : les variables qui comptent le plus, et la comparaison entre départs réels et prévus dans chaque groupe.
- **Fiabilité** : les mesures sur des clients que le modèle n'a pas vus.

## Résultats

Mesures sur 1 409 clients de test :

| | Version précédente | Version actuelle |
| --- | --- | --- |
| Risque moyen annoncé (départs réels : 26,5 %) | 41,9 % | **26,7 %** |
| Erreur des probabilités (score de Brier, plus bas = mieux) | 0,166 | **0,136** |
| Qualité du classement (AUC) | 0,844 | 0,846 |

En contactant les 20 % de clients les plus risqués, on touche 51 % de ceux qui vont partir.

## Méthode

**Le modèle** est une régression logistique sur 14 caractéristiques du client et son ancienneté, avec une courbe pour l'ancienneté car le risque chute surtout pendant les premiers mois. En validation croisée, LightGBM ne fait pas mieux (AUC de 0,846 contre 0,849).

**Les explications** sont exactes. La régression additionne un effet par variable : on compare chaque effet à sa moyenne, puis on convertit l'écart en points de probabilité. La somme des barres est égale à la différence entre le risque du client et celui du client au profil moyen, et un test le vérifie.

**Les variables écartées** sont les montants facturés, qui découlent des services et de l'ancienneté, le sexe et la vie en couple. Les retirer ne dégrade pas les prévisions.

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
| `src/api.py`, `src/ui/app.py` | API FastAPI et interface Streamlit |

## Données et licence

Jeu de données [Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) publié par IBM : 7 043 clients d'un opérateur fictif en Californie. Le code est sous licence [MIT](LICENSE).
