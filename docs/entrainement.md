# Entraînement PPO et comparaison

Question : une récompense écrite par le LLM entraîne-t-elle l'agent aussi bien qu'une référence experte ?
Tableaux, courbes et détail de chaque épisode : `results/entrainement/`.

## Protocole

- PPO (stable-baselines3), mêmes réglages partout : `configs/ppo.json`, repris de `text2reward-entrepot`.
- 5 graines (0 à 4). Seule la récompense change d'une condition à l'autre.
- Évaluation sans exploration, sur des situations jamais vues à l'entraînement. Les courbes sont mesurées sur ces
  mêmes situations, mais ne servent à choisir ni modèle ni réglage.
- Aucun entraînement n'a été écarté.
- **Budget de la grille** : 819 200 pas, fixé par un essai pilote (récompense B, graine 100, évalué sur `train`)
  qui atteint 100 % vers 655 000 pas. Budget de l'entrepôt : 65 536 pas, celui de l'expérience d'origine.

## Grille 7 x 7 : 312 paires de test, 5 entraînements par condition

| Condition | Réussite | Pas si réussite | Collisions par épisode | Temps CPU |
|---|---|---|---|---|
| A, sparse | 95.0 % ± 1.8 | 5.04 | 1.94 | 125 s |
| B, référence experte | 99.9 % ± 0.3 | 5.17 | 0.05 | 132 s |
| C, écrite par le LLM | 99.9 % ± 0.1 | 5.17 | 0.03 | 168 s |

90 % de réussite sont atteints vers 410 000 à 512 000 pas avec B et C, et vers 676 000 à 737 000 pas avec A.
Sur les paires qui demandent un détour par une porte, A réussit 87 % des épisodes, B et C 100 %.
C est plus lente à calculer que B, car elle refait la recherche du plus court chemin à chaque appel.

![Grille](../results/entrainement/courbes_grille.png)

## Entrepôt : 24 livraisons de test par entraînement

Réussite = la consigne est respectée (trajet le plus court pour express, aucune secousse pour fragile).

| Récompense | Entraînements | Consigne respectée | Colis livré |
|---|---|---|---|
| Express, référence experte | 5 | 100 % | 100 % |
| Express, LLM | 15 | 99.4 % ± 2.2 | 99.4 % |
| Fragile, référence experte | 5 | 100 % | 100 % |
| Fragile, LLM avec `smooth_cost` | 15 | 93.6 % ± 14.5 | 93.6 % |
| Fragile, LLM sans `smooth_cost` | 15 | 46.7 % ± 35.2 | 56.7 % |
| Fragile, référence experte, 1re version | 5 | **0 %** | 100 % |

Les groupes LLM réunissent 3 récompenses x 5 graines.

![Entrepôt](../results/entrainement/courbes_entrepot.png)

## L'échec de la première référence experte

La première version pénalisait le sol irrégulier de 1. Mais y entrer fait baisser `smooth_cost` de 5 : chaque case
irrégulière rapportait donc +4, contre +1 pour une case normale. Le calcul exact du meilleur trajet donnait
pourtant le détour. PPO a appris la traversée dans les 5 entraînements : 100 % des colis livrés, 0 % sans secousse.

L'échec a été vu sur les plans de test. La pénalité de 4 vient du calcul ci-dessus, puis a été confirmée sur les
plans pilotes (0 % avant, 100 % après, graines 100 et 101).

## Limites à annoncer

- **Les références expertes (B, express, fragile) ont été codées avec Claude**, pas par un expert humain indépendant.
  B et C ont la même forme : l'égalité entre B et C était en partie attendue.
- La référence fragile a eu droit à une correction, les récompenses du LLM non.
- C est une seule récompense générée ; les 10 autres de la grille n'ont pas été entraînées.
- Les 15 entraînements d'un groupe LLM ne sont pas indépendants : ils partagent 3 récompenses.
- Temps CPU mesurés avec deux entraînements en parallèle sur la même machine.

## Commandes

```bat
python -m text2reward.training.grille
python -m text2reward.training.entrepot
python -m text2reward.training.courbes
```
