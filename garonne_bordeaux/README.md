# La Garonne à Bordeaux : prévoir la hauteur d'eau

Notebooks du challenge ML-Arena « La Garonne à Bordeaux », défi
[« Prévention des risques à Bordeaux Métropole »](https://defis.data.gouv.fr/defis/prevention-des-risques-a-bordeaux-metropole)
de l'Open Data University : chaque heure, votre agent reçoit les 21 derniers jours
de 9 stations Vigicrues (Hub'Eau) et prévoit la hauteur d'eau à Bordeaux pour les
24 heures suivantes. Score : l'erreur moyenne en cm (plus bas = mieux), sur les
vraies mesures.

| Notebook | | Colab |
|---|---|---|
| `agent_baseline.ipynb` | télécharger 30 jours de Hub'Eau, évaluer trois agents comme le challenge, déposer le meilleur | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/garonne_bordeaux/agent_baseline.ipynb) |
| `data_tour.ipynb` | sans compte : la marée qui remonte le fleuve, vives-eaux et mortes-eaux, le débit amont, la marée de la veille | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ml-arena/competition-baseline/blob/main/garonne_bordeaux/data_tour.ipynb) |

**Contrat :**

```python
class Agent:
    def predict(self, rows, issue_time):
        df = pd.DataFrame(rows)    # timestamp, station, grandeur (H en cm, Q en m³/s), value
        return {"bordeaux_cm": [...]}    # 24 hauteurs : issue_time + 1 h ... + 24 h
```

Repères (erreur moyenne, mesures du 29 novembre au 7 décembre 2026) : persistance
`181,8` · ondes de marée + débit amont `24,0` · agent de départ (24 h 50 min plus
tôt) `15,3` · régression sur les marées passées (le notebook) `10,2`.
