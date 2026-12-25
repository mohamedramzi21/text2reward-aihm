# Avancement du projet

| Étape | État |
|---|---|
| Interfaces communes (`docs/interfaces.md`) | fait |
| Génération de la récompense par le LLM et correction par exécution | fait |
| Variation : tests de propriétés et contre-exemples | fait |
| Environnement et split train / test | fait |
| Récompenses A (sparse) et B (dense manuelle) | fait |
| Prédiction écrite sur A, B et C, avant le premier entraînement | à faire |
| Entraînement PPO, même configuration pour A, B et C | à faire |
| Essai court pour fixer le nombre de pas d'entraînement | à faire |
| 15 entraînements : 3 conditions x 5 graines | à faire |
| Évaluation sur le split `test`, tableau et courbes | à faire |
| Analyse des résultats et des échecs | à faire |

## Règles de comparaison

- Même environnement, même budget de pas et mêmes hyperparamètres pour A, B et C.
- Métriques : taux de réussite, nombre de pas des épisodes réussis, collisions, temps CPU.
- La récompense cumulée ne sert jamais à comparer les conditions : leurs échelles sont différentes.
- Les graines ratées sont gardées et analysées.
